"""Compare a single development-selected complete policy to a fixed expanded board.

The board gives a hypothetical perfect closer to each competing first reader.
Realizable complete success cannot exceed this upper envelope. No extra model
queries or diagnostic labels enter a response. The benchmark and the six
closing forms are the scope of the analysis.
"""
import argparse
import itertools
from pathlib import Path
from statistics import mean

import numpy as np

from . import bounded, cascade as cs, cascade_run as direct, closure_chain as close
from . import efficient, one_bit_study as ob, rankings, rival_result as rival, seal, span_study as span
from . import upper_gap as prior, weak_read as weak
from .engine import RUN, checksum, identity
from .make import load
from .measure import inference
from .record import public
from .search import SEEDS, SIZES

ROOT=cs.ROOT/"envelope"
REFERENCE="cascade/full-certain"
TERMINAL="average"
ALPHA=.025
PAPER=Path("docs/paper/revisit")


def names():
    pool=prior.register()["sensitivity"].copy()
    pool.extend("bits/"+str(n)+"/"+s for n,s in itertools.product(ob.bit.PAY,ob.OPTIONS))
    pool.extend("weak/"+a+"-"+m+"-"+k for a,m,k in
                itertools.product(weak.amount.DESIGNS,weak.GOALS,(*weak.KEYS,"given")))
    pool.extend("span/"+a+"-"+m for a,m in itertools.product(span.ARMS,span.GOALS))
    pool.extend("key/"+a+"-"+p+"-"+s for a,p,s in
                itertools.product(weak.KEYS,("choose","verify"),rival.CHOICES))
    pool.extend("cascade/"+s for s in cs.NAMES)
    assert len(pool)==len(set(pool))==275 and REFERENCE in pool
    return pool


def scope():
    return dict(reference=REFERENCE,closer=TERMINAL,methods=names(),alpha=ALPHA,seeds=list(SEEDS),sizes=list(SIZES),
                rule_set=cs.protocol("read"),audit=checksum(direct.plan()),
                note="Exploratory study after development, before either first held-out evaluation. "
                     "Additional configurations include controls, repeated baselines and different feedback volumes. "
                     "Report conditional point comparisons and a one-sided upper bound on the best possible complete "
                     "score gap given any of these first actions. The same bound covers the first-action gap. "
                     "The two sizes share a 0.05 error budget. Do not claim significance across separate studies.",
                files={k:identity(f"revisit/{k}.py") for k in ("upper_gap","closure_chain","bounded","one_bit_study",
                       "span_study","rankings","weak_read","rival_result","cascade_run","cascade_envelope")})


def version(register=False):
    path=ROOT/"plan.json"
    doc=scope()
    if register and not path.exists():
        assert all(not (RUN/"columns"/str(b)/"test").exists() for b in SIZES)
        seal.commit(path,doc)
    assert seal.read(path)==doc
    return checksum(doc)


def extras(b,part):
    data=seal.read(ob.ROOT/part/f"{b}.json")
    assert data["study"]==ob.stamp()
    for quota,block in data["results"].items():
        for code,runs in block.items():
            assert [r["seed"] for r in runs]==list(SEEDS)
            x=np.mean([(r["scores"] if r["final"] else data["baseline"])["joint"] for r in runs],axis=0)
            assert abs(x.mean()-data["plots"][quota][code]["approved"]["joint"])<1e-12
            yield "bits/"+quota+"/"+code,x
    d=seal.read(weak.ROOT/part/f"{b}.json")
    assert d["protocol"]==weak.registered() and checksum(load(part))==d["records"]
    for code,runs in d["results"].items():
        assert [r["seed"] for r in runs]==list(SEEDS)
        yield "weak/"+code,np.mean([d["outcomes"][z["final"]]["values"]["joint"] for z in runs],axis=0)
    v=seal.read(rival.dest(b,part))
    assert v["base"]==rival.basic(b,part)
    for k,m in v["scores"].items():
        if k=="demonstrated-queries":
            assert [q["final"] for q in d["results"]["rank-joint-demonstrated"]]==m["actions"]
            continue
        x=np.mean([v["outcomes"][q]["per"]["joint"] for q in m["actions"]],axis=0)
        assert abs(x.mean()-m["avg"]["joint"])<1e-12
        yield "key/"+k,x
    a=seal.read(span.ROOT/part/f"{b}.json")
    assert a["registered"]==span.registered()
    for k,runs in a["methods"].items():
        if k.startswith("standard-"):
            continue
        assert [q["seed"] for q in runs]==list(SEEDS)
        yield "span/"+k,np.mean([a["table"][q["approved"]["actions"]]["per"]["joint"] for q in runs],axis=0)
    z=seal.read(cs.ROOT/part/f"{b}.json")
    assert z["run"]==cs.protocol("read")
    for k in cs.NAMES:
        yield "cascade/"+k,np.mean([x["outcomes"]["joint"] for x in z["policies"][k]],axis=0)


def terminal(b,part):
    held=efficient.data(b,part)
    turns=list(map(public,held.rows))
    earlier=seal.read(cs.ROOT/part/f"{b}.json")["policies"]["full-certain"]
    bank=close.bank(b,part)
    columns={k:[] for k in close.CLOSERS}
    calls=[]
    for t,rec in zip(SEEDS,earlier,strict=True):
        model=direct.Interpreter.build(b,t)
        acts,cost,_=direct.evaluated(model,"full-certain",turns,held.obs)
        assert checksum(acts)==rec["actions"]
        calls.append(mean(cost))
        for k in columns:
            path=close.route(held.rows,acts,bank,k)
            stats=close.score(held.rows,path,k)
            assert stats["first"]==rec["outcomes"]["joint"]
            columns[k].append(stats)
    report={}
    for k,runs in columns.items():
        scores=close.aggregate(runs)
        runs_by_trial=[{f:mean(d[f]) for f in d} for d in runs]
        report[k]=dict(values=scores,averages={f:mean(v) for f,v in scores.items()},seeds=runs_by_trial,
                       first=mean(calls),extra=close.calls(k)*mean(scores["ask"]))
    return report


def monitor(b,part,extended):
    keys=[x["source"] for x in load(part)[::4]]
    data=rankings.data(b,part,keys)
    v={key:np.asarray([x[i] for i in keys]) for key,x in data.items()}
    v.update(prior.early(b,part,keys))
    if extended:
        v.update(prior.extra_systems(b,part,keys))
    mode="sensitivity" if extended else "methods"
    ref=seal.read(prior.ROOT/part/f"{mode}-{b}.json")
    assert set(v)==set(ref["results"]) and ref["source_key"]==checksum(keys)
    for k,x in v.items():
        assert ref["results"][k]["source_checksum"]==checksum(x.tolist())
    for k,y in extras(b,part):
        assert k not in v
        v[k]=y
    assert len(v)==len(data)+20+104+34*int(extended)
    assert set(v)<=set(names()) and all(len(z)==len(keys) for z in v.values())
    if part=="test":
        assert extended and set(v)==set(names())
    return v,keys


def report(b,part,full,stamp):
    if part=="test":
        assert all(seal.finished(size) for size in SIZES)
    table,keys=monitor(b,part,full)
    chain=terminal(b,part)
    target=np.asarray(chain[TERMINAL]["values"]["six"])
    assert (target<=table[REFERENCE]).all()
    results={}
    for name,first in table.items():
        assert np.isfinite(first).all() and 0<=first.min()<=first.max()<=1
        d=first-target
        results[name]=dict(score=float(first.mean()),gap=float(d.mean()),upper=bounded.upper(d,ALPHA),
              diff=checksum(d.tolist()),more=int((d>1e-12).sum()),less=int((d< -1e-12).sum()))
    best=max(z["score"] for z in results.values())
    bound=max(z["upper"] for z in results.values())
    winners=sorted(k for k,z in results.items() if best-z["score"]<1e-12)
    rank=1+sum(z["score"]>table[REFERENCE].mean()+1e-12 for z in results.values())
    drive=sorted(k for k,z in results.items() if bound-z["upper"]<1e-12)
    naive=bounded.upper(1-target,ALPHA)
    assert bound<=naive+1e-12
    contrasts={name:inference(target-table[name]) for name in
               (prior.REFERENCE,"grpo","paired","hidden","key_numbers","cascade/full-single","cascade/full-linked")}
    stats=dict(alpha=ALPHA,board=results,source=checksum(keys),n=len(keys),readers=len(results),
               first=results[REFERENCE]["score"],six=float(target.mean()),winner=winners,highest=best,rank=rank,
               gap=best-float(target.mean()),upper=bound,driver=drive,ceiling=naive,
               closing=chain,paired=contrasts,part=part,b=b,plan=stamp)
    location=ROOT/part/f"{b}.json"
    if part=="test":
        seal.commit(location,stats)
    else:
        from .engine import atomic
        atomic(location,stats)
    print(part,b,len(table),rank,winners[:3],drive[:3],*(round(100*stats[k],3)
         for k in ["first","six","highest","gap","upper","ceiling"]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("register","dev","test"))
    p.add_argument("--extended",action="store_true")
    args=p.parse_args()
    stamp=version(args.part=="register")
    print(stamp,len(names()),flush=True)
    if args.part!="register":
        for b in SIZES:
            report(b,args.part,args.part=="test" or args.extended,stamp)
