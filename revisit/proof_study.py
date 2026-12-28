"""Fresh-panel and original-panel checks of bounded verification.

The formal outcome measures come from the original study. The grader
below is a hypothetical external service and never changes a policy.
"""
import argparse
from functools import lru_cache
from statistics import mean

from . import fixed, minimum_edits as exact, proof_policy as proof, public_links
from . import strong_rules, verify_edits as v
from .engine import RUN, checksum, identity
from .make import load
from .policy import render, read_columns
from .record import grade, public, read
from .search import SIZES, config_tuple
from .seal import commit, finished, read as logged

ROOT=public_links.ROOT/"ordering"
PARTS=("confirm","test")
POLICIES=("script","reader")
SECTIONS=5


def unique(b):
    proposals={}
    for s in v.specs(b):
        a,c=s["prior"],s["proposed"]
        d=checksum([a,c])
        proposals[d]=dict(prior=a,proposed=c,pair=d)
    return proposals


def signature():
    files=("record","policy","search","fixed","strong_rules","heuristics","make","engine","public_links",
           "verify_edits","minimum_edits","proof_policy","proof_study")
    return dict(choices={str(b):unique(b) for b in SIZES},parts=list(PARTS),panels=SECTIONS,
                programs={p:identity("revisit/"+p+".py") for p in files},
                scale={"per":192,"gain":4,"loss":5,"extra_per_100":1},
                partition="Order by digest of new opening text and assign cyclically to five panels",
                order="Public turn digests in each direction. Lowest digest first.",
                primary="script vs priority given opposite pairs, count per block and pair of policies",
                hints=list(POLICIES),baselines=["ordered","priority","minimum"],
                mixed="Alternate hints with priority and cache prior queries. Start with the hints.",
                stress="negated reader hints on opposing pairs, used for ordering only",
                evidence={str(b):identity(exact.HERE/f"{b}.json") for b in SIZES})


def register():
    p=ROOT/"plan.json"
    if not p.exists():
        assert not any((RUN/"columns").glob("*/test*/*.jsonl"))
        assert not any((ROOT/"confirm").glob("*.json"))
    obj=signature()
    commit(p,obj)
    print("Ordered checks",checksum(obj),[len(c) for c in obj["choices"].values()])


def cases(part,b,turns):
    if part=="confirm":
        for s in v.specs(b):
            yield (s,turns[4*s["start"]:4*s["stop"]])
    else:
        groups=sorted({u.opening for u in turns},key=checksum)
        keys={p:i%SECTIONS for i,p in enumerate(groups)}
        for panel in range(SECTIONS):
            data=[t for t in turns if keys[t.opening]==panel]
            assert len(data)//4 in (204,205)
            for recipe in unique(b).values():
                yield recipe|dict(partition=panel),data


def blocks(turns,arm):
    links=public_links.cluster(turns)
    for t in sorted({links[a].source[0] for a in turns},key=public_links.name):
        p=links[t]
        if arm=="turn":
            yield p.source
        else:
            if arm=="wording":
                s=next(a for a in p.source if a!=t and a!=p.opposite)
            else:
                s=p.restatement
            yield t,s,p.opposite,links[s].opposite


def signcheck(arm,cases,m,oracle,threshold,hints):
    # The live interface returns a success bit on the current action only.
    # Minimal certificates and consistency checks are computed afterwards.
    systems={}
    details={}
    for k,flag in (("ordered",False),("priority",True)):
        base,tape=proof.plain(cases,arm,oracle,threshold,flag)
        systems[k]=base["queries"]
        details[k]=dict(log=checksum(tape),outcome=base["accepted"])
    if arm=="wording":
        hints["inverted"]=[tuple(1-x for x in row) for row in hints["reader"]]
    for name,guess in hints.items():
        result,trace=proof.collect(cases,arm,oracle,guess,threshold)
        systems[name]=result["queries"]
        details[name]=result|dict(log=checksum(trace),outcome=result["accepted"])
        a,z=proof.interleave(cases,arm,threshold,trace,tape)
        assert a==base["accepted"]
        systems[name+"-mix"]=z
    assert len({r["outcome"] for r in details.values()})==1
    # Retrospective calculation, with its own access to the full responses.
    n=v.BASIS[arm]
    actual=[tuple(row[j].old^(1-oracle(i,j)) for j in range(4)) for i,row in enumerate(cases)]
    assert all(v.realized(x[:n])==x for x in actual)
    reference=proof.total([v.contribution(r,t) for r,t in zip(cases,actual,strict=True)])
    assert v.reached(reference,threshold)==base["accepted"]
    minima=exact.minimize(cases,[x[:n] for x in actual],threshold)
    assert minima<=min(systems.values()) and max(systems.values())<=n*m
    nwrong={name:sum(s!=t for r,u in zip(application,actual,strict=True)
                     for s,t in zip(r,u[:n],strict=True)) for name,application in hints.items()}
    return dict(counts=systems|dict(minimum=minima),actual=list(reference),accepted=base["accepted"],
                wrong=nwrong,details=details)


def compute(b,part):
    spec=signature()
    assert spec==logged(ROOT/"plan.json")
    if part=="test":
        assert finished(b)
        assert logged(ROOT/"confirm"/f"{b}.json")["plan"]==checksum(spec)
    rows=load(part)
    turns=list(map(public,rows))
    references=dict(zip(turns,rows,strict=True))
    values=dict(zip(turns,read_columns(b,turns,part),strict=True))
    assert len(values)==len(turns)

    @lru_cache(None)
    def control(t,config):
        return render(t,values[t],config)

    @lru_cache(None)
    def instruction(t,name):
        a=strong_rules.answer(t) if name=="script" else fixed.combined(t,values[t],True)
        return read(t).legal().index(a)

    @lru_cache(None)
    def item(t,origin,change):
        record=read(t)
        old,new=[control(t,c) for c in (origin,change)]
        return v.Item(record.legal().index(old),record.legal().index(new),
                      int(record.actions[old]>=2),int(record.actions[new]>=2))

    output=[]
    solved={}
    for job,selection in cases(part,b,turns):
        n=len(selection)//4
        limits=((4*n+191)//192,-((5*n)//192),-((4*n)//100))
        if part=="confirm":
            assert limits==v.THRESHOLD
        before,after=map(config_tuple,[job["prior"],job["proposed"]])
        key=checksum([before,after,job.get("partition",job.get("step"))])
        if key not in solved:
            records={}
            for arm,width in v.BASIS.items():
                units=list(blocks(selection,arm))
                proposals=[tuple(item(t,before,after) for t in g) for g in units]
                hints={name:[tuple(instruction(t,name) for t in g[:width]) for g in units] for name in POLICIES}
                def query(i,j):
                    t=units[i][j]
                    return grade(references[t],control(t,before))["hit"]
                records[arm]=signcheck(arm,proposals,n,query,limits,hints)
            assert len({tuple(v["actual"]) for v in records.values()})==1
            solved[key]=records
        records=solved[key]
        if part=="confirm":
            assert records["turn"]["accepted"]==job["audit"]["accepted"]
            truth=job["audit"]
            assert records["turn"]["actual"]==[truth["net"],-truth["breaks"],-round(768*truth["unsupported_delta"])]
        output.append(dict(job=checksum(job),pair=checksum([before,after]),panel=job.get("partition",job.get("step")),
                           n=n,limits=list(limits),counts=records))
        print(b,part,len(output),n,records["wording"]["accepted"],records["wording"]["counts"],flush=True)
    assert len(output)==(24 if part=="confirm" else SECTIONS*len(unique(b)))
    dest=ROOT/part/f"{b}.json"
    commit(dest,dict(plan=checksum(spec),data=output))
    for k in v.BASIS:
        summaries=[z["counts"][k]["counts"] for z in output]
        print("RESULT",part,b,k,len(summaries),
              {m:round(mean(r[m] for r in summaries),3) for m in summaries[0]},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=("register",*PARTS))
    p.add_argument("sizes",type=int,nargs="*")
    a=p.parse_args()
    if a.split=="register":
        register()
    else:
        for b in a.sizes or SIZES:
            compute(b,a.split)
