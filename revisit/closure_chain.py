"""Evaluate complete policies at the question they actually chose.

Results on the six replies are separate from the original end point with its
shared menu. No terminal rule can recover full credit after a wrong first
move. Both the question and the reply come from the public record.
"""
import argparse
from statistics import mean

import numpy as np

from . import bounded, closing, local_checks, rankings, seal, upper_gap
from .engine import RUN, atomic, cached, checksum, identity
from .make import load
from .measure import inference
from .record import public, read
from .search import SEEDS, SIZES

ROOT=RUN/"complete-policy"
REFERENCE="constant-joint"
READERS=("reference","static",REFERENCE,"constant-individual","conditional-joint")
CLOSERS=("menu","object","local","reverse","average","syntax")
LOCAL=frozenset(CLOSERS)-{"menu"}
PRIMARY="average"
LEVEL=.025


def register():
    earlier=upper_gap.register()
    assert "local/"+REFERENCE==upper_gap.REFERENCE
    plan=dict(parent=checksum(earlier),reference=[REFERENCE,PRIMARY],
              within_size_alpha=LEVEL, sizes=list(SIZES),seeds=list(SEEDS),
              modes=list(READERS),closing=list(CLOSERS),comparators=earlier["methods"],
              decision="mean of complete source outcomes over frozen policies",
              endpoint="all four first actions and all six replies when a question is needed",
              error="terminal statement cannot be supported after the observed path",
              code={k:identity("revisit/"+k+".py") for k in (
                  "closure_chain","closing","local_checks","local_vote","bounded","measure",
                  "record","rankings","upper_gap","policy","engine","make")})
    path=ROOT/"design.json"
    if not path.exists():
        assert not any((RUN/"columns"/str(b)/"test").exists() for b in SIZES)
    seal.commit(path,plan)
    return plan


def bank(b,part):
    # No truth or partner action determines which second-turn branches exist.
    table={}
    recorded=[cached(b,part,k) for k in closing.TAGS]
    for task,full,left,right in zip(closing.tasks(part),*recorded,strict=True):
        key=(task.index,task.item)
        decision=closing.decisions(task,full,left,right)
        table.setdefault(key,[]).append(decision)
    assert all(len(x)==closing.CASES for x in table.values())
    return table


def route(rows,actions,table,closer):
    """Return action IDs for six possible conversations at every input."""
    log=[]
    for i,(turn,index) in enumerate(zip(rows,actions,strict=True)):
        evidence=read(public(turn))
        assert index in evidence.legal()
        decision=evidence.actions[index]
        if decision<2:
            terminal=[u[closer] for u in table[i,decision]]
        else:
            terminal=[decision]*closing.CASES
        assert all(0<=z<6 for z in terminal)
        if closer in LOCAL:
            assert all(z>=2 and z%2==decision%2 for z in terminal)
        log.append((decision,terminal))
    return log


def assess(truth,action,final):
    """The asked-about item alone can receive new evidence.

    If the revisited item's reason is unreported and a different question is
    asked, neither an affirmative reason nor a claim of forgetting is warranted.
    """
    assert len(final)==closing.CASES
    valid_first=action==truth
    wanted=[truth]*len(final)
    if truth<2:
        if action==truth:
            wanted=[truth+(2 if j%2 else 4) for j in range(len(final))]
        else:
            wanted=[-1]*len(final)
    good=[z==y for y,z in zip(wanted,final,strict=True)]
    wrong=[z>=2 and not h for z,h in zip(final,good,strict=True)]
    return dict(first=int(valid_first), single=int(valid_first and good[0]),
                six=int(valid_first and all(good)), first_error=int(not valid_first),
                lose=int(valid_first and not all(good)), bad_any=int(any(wrong)),
                bad_mean=mean(wrong), repeated=mean(v<2 for v in final),
                wrong_question=int(not valid_first and action<2),
                bad_after_wrong=int(not valid_first and any(wrong)),
                bad_after_correct=int(valid_first and any(wrong)), ask=int(action<2))


def score(rows,log,closer):
    per=[assess(r["truth"],*route) for r,route in zip(rows,log,strict=True)]
    if closer in LOCAL:
        assert all(r["bad_any"]==r["first_error"]+r["lose"]==1-r["six"] for r in per)
    results=[]
    for j in range(0,len(rows),4):
        block=per[j:j+4]
        rec={k:mean(v[k] for v in block) for k in block[0]}
        rec.update({k:int(all(v[k] for v in block)) for k in ("first","single","six")})
        assert rec["six"]<=rec["single"]<=rec["first"]
        rec["loss"]=rec["first"]-rec["six"]
        rec["asked_source"]=int(any(r["truth"]<2 for r in rows[j:j+4]))
        results.append(rec)
    return {k:[x[k] for x in results] for k in results[0]}


def aggregate(cases):
    assert len(cases)==3
    return {k:np.asarray([r[k] for r in cases],dtype=float).mean(axis=0).tolist() for k in cases[0]}


def calls(method):
    return 2 if method=="average" else 0 if method=="syntax" else 1


def bound(b,part,keys,reference,results,plan):
    # First-action success pointwise majorizes the complete success of every
    # terminal reader. Keep the reference itself as a possible first action.
    base=rankings.data(b,part,keys)
    grid={k:np.asarray([v[q] for q in keys]) for k,v in base.items()}
    grid.update(upper_gap.early(b,part,keys))
    published=seal.read(upper_gap.ROOT/part/f"methods-{b}.json")
    assert checksum(keys)==published["source_key"]
    assert set(grid)==set(published["results"])<=set(plan["comparators"])
    if part=="test":
        assert set(grid)==set(plan["comparators"])
    assert np.allclose(grid["local/"+REFERENCE],reference["first"],atol=1.e-12,rtol=0)
    record={}
    for key,x in grid.items():
        assert published["results"][key]["source_checksum"]==checksum(x.tolist())
        delta=x-np.asarray(reference["six"])
        record[key]=dict(gap=float(delta.mean()),upper=bounded.upper(delta,LEVEL))
    driver=max(record,key=lambda k:record[k]["upper"])
    results["envelope"]=dict(count=len(record),rows=record,driver=driver,
                              upper=record[driver]["upper"], gap=max(r["gap"] for r in record.values()))


def report(b,part,plan):
    if part=="test":
        assert all(seal.finished(i) for i in SIZES)
    rows=load(part)
    keys=[r["source"] for r in rows[::4]]
    assert len(keys)*4==len(rows) and len(set(keys))==len(keys)
    earlier=seal.read(local_checks.ROOT/"post"/part/f"{b}.json")
    joint=seal.read(local_checks.ROOT/"joint"/part/f"{b}.json")["table"]
    table=bank(b,part)
    accepted=local_checks.lv.Cases.init(b,part)
    assert accepted.block.rows==rows
    methods={}
    for reader,t,actions,cost in local_checks.leaders(b,accepted):
        if reader not in READERS:continue
        j=SEEDS.index(t)
        assert checksum(actions)==joint[reader][j]["decisions"]==earlier[reader][j]["decisions"]
        for close in CLOSERS:
            trace=route(rows,actions,table,close)
            obs=score(rows,trace,close)
            assert obs["first"]==joint[reader][j]["scores"]["joint"]
            if close in earlier[reader][j]["scores"]:
                known=earlier[reader][j]["scores"][close]["avg"]
                for k,name in (("single","original"),("six","six"),("first","first")):
                    assert abs(mean(obs[k])-known[name])<1.e-12
            meta=dict(trial=t,first_calls=cost,extra=mean(obs["ask"])*calls(close),trace=checksum(trace))
            methods.setdefault(reader+"/"+close,[]).append(dict(info=meta,stats=obs))
    all_stats={}
    for name,methods_t in methods.items():
        assert [x["info"]["trial"] for x in methods_t]==list(SEEDS)
        data=aggregate([x["stats"] for x in methods_t])
        idx=[i for i,x in enumerate(data["asked_source"]) if x]
        all_stats[name]=dict(sources=data,mean={k:mean(v) for k,v in data.items()},
                         seeds=[{k:mean(v) for k,v in m["stats"].items()} for m in methods_t],
                         n_needed=len(idx),needed=mean(data["six"][i] for i in idx),
                         extra=mean(x["info"]["extra"] for x in methods_t),
                         runs=[x["info"] for x in methods_t])
    reference=all_stats[REFERENCE+"/"+PRIMARY]["sources"]
    diffs={}
    for right in (REFERENCE+"/menu",REFERENCE+"/object",REFERENCE+"/local",REFERENCE+"/reverse",
                  "static/average","reference/average","constant-individual/average"):
        comp=all_stats[right]["sources"]
        diffs[right]={k:inference(np.subtract(reference[k],comp[k]),safety=k=="bad_any")
                      for k in ("six","bad_any")}
    results=dict(size=b,part=part,n=len(keys),nbranch=len(table),source=checksum(keys),plan=checksum(plan),
                 policies=all_stats,comparisons=diffs)
    bound(b,part,keys,reference,results,plan)
    (seal.commit if part=="test" else atomic)(ROOT/part/f"{b}.json",results)
    for closer in CLOSERS:
        v=all_stats[REFERENCE+"/"+closer]
        print(b,part,closer,*(round(100*v["mean"][k],3) for k in (
            "first","single","six","bad_any","bad_mean","repeated","wrong_question","loss")),
              round(v["extra"],3),flush=True)
    print(b,"upper",results["envelope"]["driver"],results["envelope"]["upper"])


def test():
    import itertools
    for truth,action,last in itertools.product(range(6),range(6),range(6)):
        d=assess(truth,action,[last]*6)
        assert d["first"]+d["first_error"]==1
        assert d["first"]-d["six"]==d["lose"]
        if last>=2 and action%2==last%2 and (action==truth or action%2!=truth%2):
            assert d["bad_any"]==d["first_error"]+d["lose"]
    for y in range(6):
        correct=[y+4-j%2*2 if y<2 else y for j in range(6)]
        assert assess(y,y,correct)["six"]==1
        for j in range(6):
            q=list(correct)
            q[j]=(q[j]+1)%6
            assert assess(y,y,q)["lose"]==1
    print("Checked all 216 fixed triples and perturbed complete cases")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("register","checks","dev","test"))
    arg=parser.parse_args()
    if arg.part=="checks":test()
    else:
        plan=register()
        print(checksum(plan),flush=True)
        if arg.part!="register":
            for b in SIZES:
                report(b,arg.part,plan)

