"""Minimum size of a retrospective proof of a fixed gate decision.

No grade is obtained from a held-out input or fed back into the search.
Query subsets are computed with knowledge of the full confirmation labels.
"""
import itertools
import random
from functools import lru_cache
from statistics import mean

import numpy as np

from . import public_links, verify_edits as verify
from .engine import checksum, identity
from .policy import read_columns, render
from .record import read
from .search import SIZES, config_tuple
from .seal import commit, read as logged

HERE=verify.ROOT/"minimum"
THRESHOLD=verify.THRESHOLD


def bounds(state):
    lo,hi,_=verify.envelope(state)
    # These coordinatewise extrema are always attained jointly.
    support={v for _,v in state}
    assert lo in support and hi in support
    return lo,hi


def subsets(n):
    for k in range(n+1):
        yield from itertools.combinations(range(n),k)


@lru_cache(None)
def options(moves,bits):
    state=verify.possible(moves,len(bits))
    out={}
    for subset in subsets(len(bits)):
        part=state
        for j in subset:
            part=verify.shrink(part,j,bits[j])
        v=bounds(part)
        out[v]=min(out.get(v,10),len(subset))
    return tuple((lo,hi,cost) for (lo,hi),cost in out.items())


def budget(slacks,items):
    # Cell m contains the minimum cost under losses no greater than m.
    assert slacks and min(slacks)>=0
    shape=tuple(t+1 for t in slacks)
    inf=4*len(items)+1
    best=np.zeros(shape,dtype=np.int32)
    for choices in items:
        assert min(choices.values())>=0 and (0,)*len(shape) in choices
        if choices[(0,)*len(shape)]==0:
            continue
        after=np.full(shape,inf,dtype=np.int32)
        for weight,cost in choices.items():
            assert min(weight)>=0
            if any(w>=n for w,n in zip(weight,shape,strict=True)):
                continue
            src=tuple(slice(0,n-w) for w,n in zip(weight,shape,strict=True))
            dst=tuple(slice(w,n) for w,n in zip(weight,shape,strict=True))
            np.minimum(after[dst],best[src]+cost,out=after[dst])
        best=after
    v=int(best[slacks])
    assert 0<=v<inf
    return v


def minimize(cases,assignments,threshold=THRESHOLD):
    vectors=[verify.contribution(m,verify.realized(a)) for m,a in zip(cases,assignments,strict=True)]
    score=tuple(map(sum,zip(*vectors,strict=True)))
    passes=verify.reached(score,threshold)
    if passes:
        objectives=[tuple(range(3))]
    else:
        objectives=[(j,) for j in range(3) if score[j]<threshold[j]]
    values=[]
    for axes in objectives:
        limit=tuple(score[j]-threshold[j] if passes else threshold[j]-1-score[j] for j in axes)
        items=[]
        for a,m,r in zip(assignments,cases,vectors,strict=True):
            pool={}
            for lo,hi,k in options(m,a):
                loss=tuple(r[j]-lo[j] if passes else hi[j]-r[j] for j in axes)
                pool[loss]=min(pool.get(loss,10),k)
            items.append(pool)
        values.append(budget(limit,items))
    return min(values)


def brute(cases,assignments,threshold):
    """An independent hitting-set calculation, with no use of intervals."""
    n=len(assignments[0])
    bits=n*len(cases)
    target=sum(v<<(n*i+j) for i,a in enumerate(assignments) for j,v in enumerate(a))

    def decision(mask):
        results=verify.ZERO
        for i,m in enumerate(cases):
            v=tuple((mask>>(i*n+j))&1 for j in range(n))
            results=verify.plus(results,verify.contribution(m,verify.realized(v)))
        return verify.reached(results,threshold)

    truth=decision(target)
    changes=[target^other for other in range(1<<bits) if decision(other)!=truth]
    for subset in subsets(bits):
        mask=sum(1<<j for j in subset)
        if all(mask&test for test in changes):
            return len(subset)
    raise AssertionError("no certificate")


def tests():
    rng=random.Random(38129)
    solved=0
    for n in verify.BASIS.values():
        for _ in range(48):
            m=[]
            a=[]
            value=verify.ZERO
            for i in range(8//n):
                moves=[]
                for j in range(4):
                    x,y=rng.randrange(2),rng.randrange(2)
                    c,d=rng.randrange(2),rng.randrange(2)
                    moves.append(verify.Item(x,y,c,d if y!=x else c))
                m.append(tuple(moves))
                a.append(tuple(rng.randrange(2) for _ in range(n)))
                value=verify.plus(value,verify.contribution(moves,verify.realized(a[-1])))
            for step in [(0,0,0),tuple(rng.randrange(-2,3) for _ in range(3)),(1,1,1)]:
                thr=verify.plus(value,step)
                assert brute(m,a,thr)==minimize(m,a,thr)
                solved+=1
    print("Verified",solved,"independent exhaustive optimizations",flush=True)


def inputs(b):
    rows,issue=public_links.interface("confirm")
    vals=read_columns(b,rows,"confirm")
    lookup=dict(zip(rows,vals,strict=True))

    @lru_cache(None)
    def action(t,cfg):
        return render(t,lookup[t],cfg)

    names=public_links.name
    for spec in verify.specs(b):
        before,after=[config_tuple(spec[q]) for q in ("prior","proposed")]
        turns=rows[4*spec["start"]:4*spec["stop"]]
        graph=public_links.cluster(turns)
        starts=sorted({graph[t].source[0] for t in turns},key=names)
        cases=[]
        targets=[]
        for t in starts:
            v=graph[t].restatement
            moves=[]
            y=[]
            for text in (t,v,graph[t].opposite,graph[v].opposite):
                e=read(text)
                p,q=action(text,before),action(text,after)
                old,new=[e.legal().index(k) for k in (p,q)]
                moves.append(verify.Item(old,new,int(e.actions[p]>=2),int(e.actions[q]>=2)))
                y.append(old^(1-issue(text,p)))
            assert tuple(y)==verify.realized((y[0],))
            targets.append(tuple(y))
            cases.append(tuple(moves))
        # Reference digest records exactly which decisions were compared.
        fingerprint=checksum([spec["step"],[[list(vars(q).values()) for q in g] for g in cases]])
        yield spec,cases,targets,fingerprint


def analyze(b):
    attempts=logged(verify.ROOT/f"{b}.json")
    assert all(identity("revisit/"+k+".py")==h for k,h in attempts["program"].items())
    stats=[]
    for (spec,m,y,digest),row in zip(inputs(b),attempts["rows"],strict=True):
        assert checksum(spec)==row["proposal"]
        entry=dict(task=digest,id=row["proposal"],vote=row["decision"],accepted=bool(spec["audit"]["accepted"]))
        entry["minima"]={}
        for arm,n in verify.BASIS.items():
            proof=minimize(m,[v[:n] for v in y])
            qs=[row["attempts"][f"{arm}-{q}"]["queries"] for q in ("priority","ordered")]
            assert proof<=min(qs)
            entry["minima"][arm]=[proof,*qs]
        stats.append(entry)
    data=dict(study=identity(__file__),results=stats)
    commit(HERE/f"{b}.json",data)
    for family,pool in (("all",stats),("unique",list({r["task"]:r for r in stats}.values()))):
        print(b,family,len(pool),sum(r["accepted"] for r in pool),flush=True)
        for a in verify.BASIS:
            vals=[r["minima"][a] for r in pool]
            print("  ",a,*[round(mean(x),3) for x in zip(*vals,strict=True)],
                  "matched",sum(x==y for x,y,_ in vals),flush=True)


if __name__=="__main__":
    tests()
    for b in SIZES:
        analyze(b)
