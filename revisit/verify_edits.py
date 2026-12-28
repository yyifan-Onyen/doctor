"""Certify a proposed edit without revealing every reward.

Only the confirmation stage is replayed. The full search log is read to
obtain proposals, then checked against independently computed decisions.
The spelling of the paraphrase may be completely untrusted.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import itertools
from math import comb
import random
from statistics import mean

from . import public_links
from .engine import RUN, checksum, identity
from .policy import read_columns, render
from .record import public, read
from .search import SIZES, SEEDS, config_tuple
from .seal import commit, read as logged

ROOT=public_links.ROOT/"certification"
THRESHOLD=(4,-5,-7)
BASIS={"turn":4,"wording":2,"source":1}
K=10
ZERO=(0,0,0)


def plus(a,b):
    return a[0]+b[0],a[1]+b[1],a[2]+b[2]


def difference(a,b):
    return a[0]-b[0],a[1]-b[1],a[2]-b[2]


def reached(a,threshold):
    return all(u>=v for u,v in zip(a,threshold,strict=True))


def realized(bits):
    if len(bits)==4:
        return bits
    if len(bits)==2:
        a,b=bits
    else:
        a,=bits
        b=a
    return a,b,1-a,1-b


@dataclass(frozen=True)
class Item:
    old:int
    new:int
    old_closes:int
    new_closes:int


def contribution(settings,truth):
    # Coordinates are improvement, minus regressions and minus extra
    # unsupported closures. Larger values are preferable throughout.
    old=all(m.old==t for m,t in zip(settings,truth,strict=True))
    new=all(m.new==t for m,t in zip(settings,truth,strict=True))
    safety=sum(m.old_closes*(m.old!=y)-m.new_closes*(m.new!=y)
               for m,y in zip(settings,truth,strict=True))
    return int(new)-int(old),-int(old and not new),safety


@lru_cache(maxsize=None)
def possible(moves,n):
    return tuple((bs,contribution(moves,realized(bs))) for bs in itertools.product(range(2),repeat=n))


@lru_cache(maxsize=None)
def envelope(state):
    means=tuple(zip(*(v for _,v in state),strict=True))
    a=tuple(map(min,means))
    b=tuple(map(max,means))
    return a,b,difference(b,a)


@lru_cache(maxsize=None)
def shrink(state,j,answer):
    child=tuple((bs,v) for bs,v in state if bs[j]==answer)
    assert child and len(child)<len(state)
    return child


@lru_cache(maxsize=None)
def question(state,axes,greedy):
    # The uniform coin is used only as a heuristic to order questions.
    w=envelope(state)[2]
    if not any(w[i] for i in axes):
        return None
    choices=[]
    for j,z in enumerate(zip(*(bs for bs,_ in state),strict=True)):
        if min(z)==max(z):
            continue
        a,b=[envelope(shrink(state,j,u))[2] for u in (0,1)]
        change=tuple(2*w[i]-a[i]-b[i] for i in axes)
        assert min(change)>=0
        # Break ties by uncertainty resolved in the worst outcome, then
        # the remaining interval widths and a deterministic order.
        worst=tuple(w[i]-max(a[i],b[i]) for i in axes)
        score=(change,worst,tuple(w[i] for i in axes)) if greedy else ()
        choices.append((score,-j))
    priority,negative=max(choices)
    return priority,-negative


def certify(cases,arm,oracle,greedy=True,threshold=THRESHOLD):
    n=BASIS[arm]
    states=[possible(m,n) for m in cases]
    lower=upper=ZERO
    for st in states:
        lo,hi,_=envelope(st)
        lower=plus(lower,lo)
        upper=plus(upper,hi)
    calls=[]
    while not reached(lower,threshold) and reached(upper,threshold):
        active=[k for k in range(3) if lower[k]<threshold[k]]
        order=tuple(sorted(active,key=lambda k:((upper[k]-threshold[k])/(upper[k]-lower[k]),k)))
        options=[]
        for i,st in enumerate(states):
            pair=question(st,order,greedy)
            if pair is None:
                continue
            score,bit=pair
            options.append((score,-i,bit))
            if not greedy:
                break
        _,idx,j=max(options)
        i=-idx
        assert (i,j) not in calls
        calls.append((i,j))
        correct=oracle(i,j)
        bit=cases[i][j].old^(1-correct)
        before=states[i]
        states[i]=shrink(before,j,bit)
        u,v,_=envelope(before)
        a,b,_=envelope(states[i])
        lower=plus(difference(lower,u),a)
        upper=plus(difference(upper,v),b)
    assert len(calls)<=n*len(cases)
    assert reached(lower,threshold) or not reached(upper,threshold)
    return dict(queries=len(calls),accepted=reached(lower,threshold),lower=list(lower),upper=list(upper),
                consulted=len({i for i,j in calls}),log=checksum(calls))


def errors(shifts,score,kmax=K,threshold=THRESHOLD):
    """Exact counts for uniformly random sets of k bad restatement links."""
    init=reached(score,threshold)
    table=[Counter() for _ in range(kmax+1)]
    table[0][ZERO]=1
    groups=Counter(shifts)
    for shift,n in sorted(groups.items(),key=lambda p:p[1]):
        for k in range(kmax,0,-1):
            for j in range(1,min(n,k)+1):
                prob=comb(n,j)
                inc=tuple(j*v for v in shift)
                for prev,count in table[k-j].items():
                    table[k][plus(prev,inc)]+=count*prob
    outcomes=[]
    for k,events in enumerate(table):
        total=comb(len(shifts),k)
        assert sum(events.values())==total
        flips=sum(n for v,n in events.items() if reached(plus(score,v),threshold)!=init)
        outcomes.append(dict(k=k,flips=flips,total=total,rate=flips/total))
    return outcomes


def compatible(decision,truth):
    return all(l<=v<=u for l,v,u in zip(decision["lower"],truth,decision["upper"],strict=True))


def check():
    rng=random.Random(661)
    n=0
    for _ in range(120):
        size=rng.randrange(1,10)
        cases=[]
        truth=[]
        for i in range(size):
            settings=[]
            for j in range(4):
                close=[rng.randrange(2),rng.randrange(2)]
                a,b=[rng.randrange(2),rng.randrange(2)]
                settings.append(Item(a,b,close[a],close[b]))
            cases.append(tuple(settings))
            truth.append(realized((rng.randrange(2),)))
        values=ZERO
        shifts=[]
        for m,y in zip(cases,truth,strict=True):
            local=contribution(m,y)
            values=plus(values,local)
            bad=realized((y[0],1-y[1]))
            shifts.append(difference(contribution(m,bad),local))
        def oracle(i,j):
            return int(cases[i][j].old==truth[i][j])
        for bounds in (values,tuple(v+rng.randrange(-2,3) for v in values),plus(values,(1,0,0))):
            for a,g in itertools.product(BASIS,(False,True)):
                d=certify(cases,a,oracle,g,bounds)
                assert compatible(d,values) and d["accepted"]==reached(values,bounds)
                n+=1
            exact=errors(shifts,values,size,bounds)
            count=[0]*(size+1)
            for mask in itertools.product(range(2),repeat=size):
                p=values
                for i,flag in enumerate(mask):
                    if flag:
                        p=plus(p,shifts[i])
                count[sum(mask)]+=int(reached(p,bounds)!=reached(values,bounds))
            assert count==[z["flips"] for z in exact]
    print("Passed",n,"certificates and 360 exhaustive subset tests",flush=True)


def assess(turns,old,new,oracle,expected):
    links=public_links.cluster(turns)
    starts=sorted({links[t].source[0] for t in turns},key=public_links.name)
    blocks=[]
    cases=[]
    for t in starts:
        q=links[t]
        # Within each wording, the companion agrees in exactly one passage.
        texts=(t,q.restatement,q.opposite,links[q.restatement].opposite)
        assert set(texts)==set(q.source)
        blocks.append(texts)
        def move(a):
            e=read(a)
            i=e.legal().index(old[a])
            j=e.legal().index(new[a])
            return Item(i,j,int(e.actions[old[a]]>=2),int(e.actions[new[a]]>=2))
        cases.append(tuple(map(move,texts)))
    assert len(blocks)==192

    def query(i,j):
        t=blocks[i][j]
        return oracle(t,old[t])

    attempts={}
    for arm,greedy in itertools.product(BASIS,(False,True)):
        stamp=arm+("-priority" if greedy else "-ordered")
        attempts[stamp]=certify(cases,arm,query,greedy)
    # Independent accounting for the sensitivity calculation. No orientation
    # is supplied to certify; its sole source of outcomes is query.
    score=ZERO
    distortions=[]
    for i,m in enumerate(cases):
        y=m[0].old^(1-query(i,0))
        nominal=contribution(m,realized((y,)))
        score=plus(score,nominal)
        changed=contribution(m,realized((y,1-y)))
        distortions.append(difference(changed,nominal))
    assert list(score)==[expected["net"],-expected["breaks"],-round(768*expected["unsupported_delta"])]
    assert all(compatible(d,score) and d["accepted"]==expected["accepted"] for d in attempts.values())
    assert reached(score,THRESHOLD)==expected["accepted"]
    return dict(decision=expected["accepted"],score=list(score),attempts=attempts,
                sensitivity=errors(distortions,score))


def specs(b):
    for t,arm in itertools.product(SEEDS,("paired","hidden")):
        filename=RUN/"search"/str(b)/f"evidence-{arm}-{t}.json"
        score=logged(filename)
        for j,r in enumerate(score["rounds"]):
            if not r.get("audit"):
                continue
            edit,=[z for z in r["edits"] if z["label"]==r["proposed"]]
            start=192*j
            yield dict(arm=arm,seed=t,step=j,prior=r["origin"],proposed=edit["cfg"],audit=r["audit"],
                       source=identity(filename),start=start,stop=start+192)


def verify(b):
    turns,issue=public_links.interface("confirm")
    vals=read_columns(b,turns,"confirm")
    @lru_cache(None)
    def outputs(cfg):
        return {a:render(a,s,cfg) for a,s in zip(turns,vals,strict=True)}
    data=[]
    history=list(specs(b))
    assert len(history)==24
    for spec in history:
        begin,end=spec["start"],spec["stop"]
        before=outputs(config_tuple(spec["prior"]))
        after=outputs(config_tuple(spec["proposed"]))
        inputs=turns[4*begin:4*end]
        row=assess(inputs,before,after,issue,spec["audit"])
        data.append(dict(proposal=checksum(spec),arm=spec["arm"],trial=spec["seed"],step=spec["step"],**row))
        print(b,spec["arm"],spec["seed"],spec["step"],row["decision"],
              *[v["queries"] for v in row["attempts"].values()],
              *[round(row["sensitivity"][k]["rate"],4) for k in (1,2,5,10)],flush=True)
    stamp={k:identity("revisit/"+k+".py") for k in ("verify_edits","search","public_links","record","policy")}
    commit(ROOT/f"{b}.json",dict(rows=data,program=stamp,proposals=checksum(history)))
    return data


def main():
    check()
    for size in SIZES:
        data=verify(size)
        for arm in ("paired","hidden","both"):
            current=data if arm=="both" else [q for q in data if q["arm"]==arm]
            print(size,arm,len(current),sum(r["decision"] for r in current),
                  [round(mean(r["attempts"][n]["queries"] for r in current),2) for n in current[0]["attempts"]],
                  [sum(r["sensitivity"][k]["flips"]>0 for r in current) for k in (1,2,5,10)],
                  [round(mean(r["sensitivity"][k]["rate"] for r in current),4) for k in (1,2,5,10)],flush=True)


if __name__=="__main__":
    main()
