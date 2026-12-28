"""A separate follow-up. Validate a fixed decision and two reading schedules.

The original reserve reader keeps its comparisons and approval rule. Earlier
GPU outputs include the public prompts used here. The schedule was designed
using the development and confirmation partitions. The 768 further sources
are the only assessment for this extension.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from . import bounded, measure, probe_plan, probe_results as old
from . import read_budget as read, read_order as solver, seal
from .engine import checksum, identity
from .record import LETTERS

ROOT=read.st.ROOT/"signed-order"
PLAN=ROOT/"design.json"
SIZES=(4,8)
FIRST="constant"
UNCAPPED="reference"
NAIVE="forward"
TARGETS=("joint","full")
LEVEL=.05/(2*len(TARGETS))
CODE=("read_plan","read_budget","read_order","bounded")
SELECTED="capped"
CRITERIA=("tokens","calls")


def solve(size):
    return ROOT/f"schedule-{size}.json"


def location(size,part):
    return ROOT/part/f"choices-{size}.json"


def linked(size,part):
    path=old.path(size,part)
    record=seal.read(path)
    actions=seal.read(old.HERE/f"actions-{size}-{part}.json")
    assert record["pipeline"]==identity(old.__file__) and record["choices"]==checksum(actions)
    assert record["part"]==part and record["size"]==size
    assert set(record["arrays"])==set(record["summary"])
    if part=="reserve":assert record["plan"]==probe_plan.verify()
    return record,actions


def metadata():
    return dict(source=probe_plan.verify(),code=seal.digest(Path("revisit")/f"{k}.py" for k in CODE),
        trained={str(b):identity(solve(b)) for b in SIZES},
        previous={str(b):identity(old.path(b,"dev")) for b in SIZES},
        sizes=SIZES,n=768,reader=read.ALIGNED,trained_terms=320,order=read.TRAIN,cap=solver.RADIUS,
        choice=FIRST,unseen=read.FORMS,levels=LEVEL,
        visible="No other case, label, pair assignment or stored answer in the deployed function.",
        history="Designed after development, screening and confirmation results and the original test. "
                "Existing reserve inference files are present. No aggregate scores on that panel yet.",
        primary="Fixed empirical order minimizing input tokens on fit and screening traces. "
                "No labels for scheduling. Exact early decisions must match reading all bounded scores.",
        assessment="Every first policy in the pre-existing reserve table, averaged over its runs. "
                   "Separate one-sided limits for the gap to the population maximum over this menu, "
                   "with the capped policy included. Apply a union bound for first and full, both sizes. "
                   "These limits assume independent sources and condition on models and language templates. "
                   "The best-case closing score is the product of warranted response checks per source. The four analogous bounds against that ceiling form a separate sensitivity family.",
        resource="Input tokens and prompts per first decision, including arithmetic cases, "
                 "not wall time. Adaptive, fixed, reverse and forward order, all calls, and a hindsight minimum.",
        uncertainty="One bootstrap family for two costs by two sizes and four contrasts per cost. "
                    "Paired source resampling, maximum absolute centered standardized difference. "
                    "Do not interpret zero variation as evidence of advantage.")


def verify():
    registration=seal.read(PLAN)
    assert checksum(metadata())==checksum(registration)
    return checksum(registration)


def register():
    assert not PLAN.exists() and not (ROOT/"reserve").exists()
    for b in SIZES:
        assert not old.path(b,"reserve").exists() and not old.legacy.path(b).exists()
        assert not (old.HERE/f"actions-{b}-reserve.json").exists()
        assert checksum(read.plans(b))==checksum(seal.read(solve(b)))
    seal.commit(PLAN,metadata())
    print("Registered",verify(),flush=True)


def execute(size,part):
    if part=="reserve":
        stamp=verify()
    else:
        assert part=="dev"
        seal.commit(solve(size),read.plans(size))
        stamp="development"
    schedule=seal.read(solve(size))
    item=read.evaluate(size,part,schedule)
    full=item["output"]["always"]["acts"]
    assert all(item["output"][k]["acts"]==full for k in read.MODES if k!=UNCAPPED)
    record=dict(stamp=stamp,run=item)
    seal.commit(location(size,part),record)
    print(size,part,"fixed",checksum(record),flush=True)


def ceiling(rows,posts):
    """Each needed question must be answered correctly on the fixed final path."""
    correct=[r["ids"].index(r["truth"])for r in rows]
    truth=measure.summarize(rows,correct,posts)
    assert truth["means"]["joint"]==1
    complete=np.array([g["full"] for g in truth["groups"]])
    direct=[]
    for i,row in enumerate(rows):
        goal=row["truth"]
        if goal>=2:
            direct.append(1)
        else:
            choice=LETTERS.index(posts[2*i+goal]["text"])
            direct.append(int(row["ids"][choice]==goal+4))
    np.testing.assert_array_equal(complete,np.array(direct).reshape(-1,4).min(1))
    return complete


def gap(scores,target,maximum):
    """Invert only for one reference selected in advance; no pairwise claims."""
    reference=scores[SELECTED]
    assert len(maximum)==len(reference) and all((s<=maximum+1.e-10).all() for s in scores.values())
    point={k:float(np.mean(v-reference))for k,v in scores.items()}
    # Cache every distinct histogram. Products are permutation-invariant.
    bank={}
    bounds={SELECTED:0.}
    for k,v in scores.items():
        if k==SELECTED:continue
        diff=v-reference
        codes=np.rint(diff*3).astype(int)
        assert np.allclose(diff,codes/3,rtol=0.,atol=1e-13)
        freq=tuple(np.bincount(codes+3,minlength=7).tolist())
        if freq not in bank:bank[freq]=bounded.upper(codes/3,LEVEL)
        bounds[k]=bank[freq]
    observed=max(point.values())
    oracle=float(np.mean(maximum-reference))
    assert 0<=observed<=oracle+1.e-12
    return dict(target=target,systems=len(scores),best=[k for k in scores if abs(point[k]-observed)<1e-12],
        score=float(reference.mean()),gap=observed,upper=max(bounds.values()),best_possible=oracle,
        gap_if_perfect=float(bounded.upper(maximum-reference,LEVEL)))


def outcomes(size,part,plan):
    current=seal.read(location(size,part))
    assert current["stamp"]==plan
    record,actions=linked(size,part)
    run=current["run"]
    assert run["schedule"]==checksum(seal.read(solve(size)))
    columns=run["output"]
    original=columns[UNCAPPED]
    assert actions[read.ALIGNED]==original["acts"]
    for stat in CRITERIA:
        assert np.mean(original[stat])==record["summary"][read.ALIGNED]["counts"][stat]
    posts=measure.cached(size,part if part=="dev" else old.legacy.SPLIT,"end")
    rows=read.st.corpus(part)
    assert record["sources"]==checksum([r["source"] for r in rows])
    maximum=ceiling(rows,posts)
    arrays=old.signals(rows,columns[FIRST]["acts"],posts)
    assert np.array_equal(maximum*arrays["joint"],arrays["full"])
    for k,x in record["arrays"].items():
        assert np.array_equal(np.asarray(x["joint"])*maximum,np.asarray(x["full"])),k
    limits={}
    for target in TARGETS:
        scores={k:np.asarray(v[target]) for k,v in record["arrays"].items()}
        assert SELECTED not in scores
        scores[SELECTED]=arrays[target]
        cap=maximum if target=="full" else np.ones_like(maximum)
        limits[target]=gap(scores,target,cap)
    # Count changed choices rather than just a difference of averages.
    discord=int(np.count_nonzero(np.array(columns[FIRST]["acts"])!=np.array(original["acts"])))
    costs={k:dict(calls=float(np.mean(v["calls"])),tokens=float(np.mean(v["tokens"])),
                  skipped=float(np.mean(np.asarray(v["calls"])==0)),maximum=int(max(v["calls"])))
           for k,v in columns.items()}
    costs["minimum"]=dict(zip(CRITERIA,np.mean(run["lower"],axis=0).tolist(),strict=True))
    numbers=dict(size=size,inputs=checksum(current),old=checksum(record),limits=limits,costs=costs,
                 discord=discord,potential=int(maximum.sum()),n=len(maximum),source=record["sources"],
                 counts={k:float(z.mean()) for k,z in arrays.items()},
                 compared={k:{v:record["summary"][k]["rates"][v] for v in old.STOP}
                          for k in (old.BASE,old.PRIMARY,read.ALIGNED)})
    print(size,part,len(maximum),"point",[(k,round(100*limits[k]["score"],3),round(100*limits[k]["upper"],3))
                          for k in limits],"oracle",int(maximum.sum()),"discord",discord,flush=True)
    return numbers,columns

def differences(series):
    orders=("always",NAIVE,"backward","adaptive")
    rows=[]
    examples=[]
    for b,v in series.items():
        for metric in CRITERIA:
            for method in orders:
                delta=np.asarray(v[method][metric])-np.asarray(v[FIRST][metric])
                examples.append(delta.reshape(-1,4).mean(1))
                rows.append(f"{b}/{metric}/{method}")
    x=np.column_stack(examples)
    n,m=x.shape
    assert len(rows)==m==16
    rng=np.random.default_rng(370118)
    samples=[]
    for _ in range(40):
        wt=rng.multinomial(n,np.full(n,1./n),size=500)
        samples.append(wt@x/n)
    draws=np.concatenate(samples)
    avg=x.mean(0)
    sd=draws.std(0,ddof=1)
    ok=np.ptp(x,axis=0)>0
    z=np.max(np.abs((draws[:,ok]-avg[ok])/sd[ok]),axis=1,initial=0.)
    cut=float(np.quantile(z,.95,method="higher"))
    return dict(seed=370118,n=n,draws=len(z),cut=cut,
                savings={key:dict(estimate=float(v),interval=[float(v-cut*s),float(v+cut*s)] if varying else None)
                         for key,v,s,varying in zip(rows,avg,sd,ok,strict=True)})


def report(part):
    if part=="reserve":
        stamp=verify()
        assert (old.HERE/"comparison-reserve.json").exists()
    else:
        assert part=="dev"
        stamp="development"
    panels={}
    raw={}
    for b in SIZES:
        panels[str(b)],raw[b]=outcomes(b,part,stamp)
    assert panels["4"]["source"]==panels["8"]["source"]
    results=dict(size=panels,tests=differences(raw),stamp=stamp)
    seal.commit(ROOT/part/"results.json",results)
    print(part,"final",checksum(results),flush=True)


def develop():
    solver.tests()
    for b in SIZES:execute(b,"dev")
    report("dev")


def run():
    for b in SIZES:execute(b,"reserve")
    print("Sealed responses",checksum({str(b):identity(location(b,"reserve"))for b in SIZES}))


if __name__=="__main__":
    commands=dict(develop=develop,register=register,verify=lambda:print(verify()),run=run,report=lambda:report("reserve"))
    parser=ArgumentParser()
    parser.add_argument("action",choices=commands)
    commands[parser.parse_args().action]()

