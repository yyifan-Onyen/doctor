"""Prediction-assisted certification with a deterministic stopping rule.

Only bit requests returned by oracle() eliminate hypotheses. The optional
hint controls the order of requests. It never enters the stopping test.
"""
from functools import lru_cache
import itertools
import random

import numpy as np

from . import minimum_edits as exact, verify_edits as gate


def total(vectors):
    return tuple(map(sum,zip(*vectors,strict=True)))


def interval(states):
    items=[gate.envelope(s) for s in states]
    return total([lo for lo,_,_ in items]),total([hi for _,hi,_ in items])


def verdict(lo,hi,threshold):
    if gate.reached(lo,threshold):
        return True
    if not gate.reached(hi,threshold):
        return False
    return None


@lru_cache(None)
def choices(state,hint):
    # Replace stale hints on variables already answered by the grader.
    free=[]
    bs=list(hint)
    for j,z in enumerate(zip(*(x for x,_ in state),strict=True)):
        if min(z)!=max(z):
            free.append(j)
        else:
            bs[j]=z[0]
    desired=dict(state)[tuple(bs)]
    pairs={}
    for idx in exact.subsets(len(free)):
        qs=tuple(free[j] for j in idx)
        part=state
        for j in qs:
            part=gate.shrink(part,j,hint[j])
        event=exact.bounds(part)
        if event not in pairs:
            pairs[event]=qs
    return desired,tuple((x,y,z) for (x,y),z in pairs.items())


def recover(capacity,lists):
    """Return a cheapest witness by tracing the multiple-choice knapsack."""
    flags=[]
    selected=[]
    for i,entries in enumerate(lists):
        if any(not any(w) and not q for w,q in entries):
            continue
        # A later choice that costs no less and consumes no less slack is redundant.
        valid=[]
        for w,q in entries:
            if any(v>u for v,u in zip(w,capacity,strict=True)):
                continue
            if not any(len(p)<=len(q) and all(a<=b for a,b in zip(s,w,strict=True)) for s,p in valid):
                valid.append((w,q))
        assert any(not any(w) for w,_ in valid)
        flags.append(i)
        selected.append(valid)
    if not selected:
        return []
    cap=tuple(min(v,sum(max(w[j] for w,_ in pool) for pool in selected)) for j,v in enumerate(capacity))
    shape=tuple(v+1 for v in cap)
    best=np.zeros(shape,dtype=np.int32)
    trace=[]
    inf=len(lists)*4+1
    for pool in selected:
        after=np.full(shape,inf,dtype=np.int32)
        slot=np.zeros(shape,dtype=np.int8)
        for k,(w,q) in enumerate(pool):
            assert min(w)>=0
            src=tuple(slice(0,n-s) for n,s in zip(shape,w,strict=True))
            dst=tuple(slice(s,n) for s,n in zip(w,shape,strict=True))
            current=best[src]+len(q)
            wins=current<after[dst]
            np.copyto(after[dst],current,where=wins)
            np.copyto(slot[dst],np.int8(k),where=wins)
        trace.append(slot)
        best=after
    optimum=int(best[cap])
    rows=[]
    for i,slot,pool in reversed(list(zip(flags,trace,selected,strict=True))):
        w,qs=pool[int(slot[cap])]
        cap=tuple(v-s for v,s in zip(cap,w,strict=True))
        assert min(cap)>=0
        rows.extend((i,j) for j in qs)
    assert len(rows)==optimum
    return sorted(rows)


def plan(states,hints,threshold):
    cells=[choices(s,h) for s,h in zip(states,hints,strict=True)]
    predicted=total([r for r,_ in cells])
    accept=gate.reached(predicted,threshold)
    goals=[(0,1,2)] if accept else [(j,) for j in range(3) if predicted[j]<threshold[j]]
    plans=[]
    for dims in goals:
        cap=tuple(predicted[j]-threshold[j] if accept else threshold[j]-1-predicted[j] for j in dims)
        samples=[]
        for r,ops in cells:
            entries=[(tuple(r[j]-lo[j] if accept else hi[j]-r[j] for j in dims),qs)
                     for lo,hi,qs in ops]
            samples.append(entries)
        witness=recover(cap,samples)
        plans.append(witness)
    ordered=min(plans,key=len)
    # A correct prediction on just this set would prove the predicted verdict.
    check=list(states)
    for i,j in ordered:
        check[i]=gate.shrink(check[i],j,hints[i][j])
    assert verdict(*interval(check),threshold)==accept
    return ordered


def collect(cases,arm,oracle,hints,threshold):
    size=gate.BASIS[arm]
    assert all(len(h)==size for h in hints)
    states=[gate.possible(m,size) for m in cases]
    low,high=interval(states)
    ledger=[]
    first_size=0
    failures=0
    passes=0
    while verdict(low,high,threshold) is None:
        ordered=plan(states,hints,threshold)
        assert ordered
        passes+=1
        if passes==1:
            first_size=len(ordered)
        for i,j in ordered:
            reward=oracle(i,j)
            value=cases[i][j].old^(1-reward)
            ledger.append((i,j,value))
            old=states[i]
            states[i]=gate.shrink(old,j,value)
            a,b,_=gate.envelope(old)
            u,v,_=gate.envelope(states[i])
            low=gate.plus(gate.difference(low,a),u)
            high=gate.plus(gate.difference(high,b),v)
            if value!=hints[i][j]:
                failures+=1
                break
            if verdict(low,high,threshold) is not None:
                break
    assert len(set((i,j) for i,j,_ in ledger))==len(ledger)
    assert passes<=1+failures
    assert interval(states)==(low,high)
    return dict(accepted=verdict(low,high,threshold),first=first_size,conflicts=failures,
                plans=passes,queries=len(ledger)),ledger


def replay(cases,arm,threshold,stream):
    n=gate.BASIS[arm]
    states=[gate.possible(m,n) for m in cases]
    lo,hi=interval(states)
    seen={}
    for i,j,value in stream:
        decision=verdict(lo,hi,threshold)
        if decision is not None:
            return decision,len(seen)
        if (i,j) in seen:
            assert seen[i,j]==value
            continue
        seen[i,j]=value
        old=states[i]
        states[i]=gate.shrink(old,j,value)
        a,b,_=gate.envelope(old)
        u,v,_=gate.envelope(states[i])
        lo=gate.plus(gate.difference(lo,a),u)
        hi=gate.plus(gate.difference(hi,b),v)
    decision=verdict(lo,hi,threshold)
    assert decision is not None
    return decision,len(seen)


def interleave(cases,arm,threshold,one,two):
    # Offline replay of two independent decision paths. Each virtual
    # strategy sees only its previous answers. A shared cache avoids
    # double billing. No path length is given to the scheduler.
    def stream():
        for a,b in itertools.zip_longest(one,two):
            if a is not None:
                yield a
            if b is not None:
                yield b
    decision,n=replay(cases,arm,threshold,stream())
    assert n<=2*min(len(one),len(two))
    return decision,n


def plain(cases,arm,oracle,threshold,priority=True):
    calls=[]
    def request(i,j):
        reply=oracle(i,j)
        t=cases[i][j].old^(1-reply)
        calls.append((i,j,t))
        return reply
    row=gate.certify(cases,arm,request,priority,threshold)
    assert replay(cases,arm,threshold,calls)==(row["accepted"],row["queries"])
    return row,calls


def tests():
    rng=random.Random(7031)
    n=0
    for arm,size in gate.BASIS.items():
        for z in range(40):
            m=[]
            y=[]
            weak=[]
            for i in range(rng.randrange(2,10)):
                work=[]
                for _ in range(4):
                    a,b,c,d=[rng.randrange(2) for k in range(4)]
                    work.append(gate.Item(a,b,c,d if b!=a else c))
                m.append(tuple(work))
                y.append(tuple(rng.randrange(2) for _ in range(size)))
                weak.append(tuple(rng.randrange(2) for _ in range(size)))
            actual=total([gate.contribution(a,gate.realized(v)) for a,v in zip(m,y,strict=True)])
            bad=[tuple(1-u for u in row) for row in y]
            def reward(i,j):
                return int(m[i][j].old==y[i][j])
            for delta in [(0,0,0),(1,0,0),tuple(rng.randrange(-3,4) for _ in range(3))]:
                threshold=gate.plus(actual,delta)
                ref=gate.reached(actual,threshold)
                minimum=exact.minimize(m,y,threshold)
                baseline,p=plain(m,arm,reward,threshold)
                assert baseline["accepted"]==ref
                for hint in (weak,bad,y):
                    decision,path=collect(m,arm,reward,hint,threshold)
                    assert decision["accepted"]==ref and decision["queries"]>=minimum
                    assert replay(m,arm,threshold,path)==(ref,len(path))
                    if hint==y:
                        assert decision["queries"]==minimum
                    result,count=interleave(m,arm,threshold,path,p)
                    assert result==ref and count>=minimum
                    n+=1
    print("Passed",n,"hint paths and interleaved controls",flush=True)


if __name__=="__main__":
    tests()
