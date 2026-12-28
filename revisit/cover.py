"""Exact selection of local checks with selective abstention.

The alphabet of two physically admissible actions permits exact evaluation
of a combined rule from the logged outcomes of its members. A vote is
visible even when it agrees with the original action. An abstention never
vetoes another reader. No component-specific gold label is used in fitting.
"""
import argparse
from dataclasses import dataclass
import itertools
import json
import random
from time import perf_counter

from . import experts,policy
from .engine import RUN,checksum,identity,cached
from .heuristics import mechanical
from .infer import key
from .make import load
from .measure import summarize
from .record import read,public,grade
from .seal import commit
from .search import SEEDS, LIMIT, Outcomes, audit, eligible, best_key, rankinfo
from .strong_rules import comparative,program

ROOT=RUN/"cover"
BRANCHES=("symbolic","legend","dual")
MODES=("individual","joint")
DEPTH=range(1,6)
N=len(experts.NAMES)
assert N==15


def output(b,condition,mode,seed):
    return ROOT/str(b)/f"{condition}-{mode}-{seed}.json"


@dataclass(frozen=True)
class Choice:
    # For each public question, recommend the primary or alternative
    # legal menu entry, or abstain on that rule.
    primary:int
    other:int
    changes:int
    supports:int

    def decide(self,mask):
        return self.other if mask&self.changes and not mask&self.supports else self.primary


def vote(e,zs,ks,condition,turn):
    numeric=comparative(e)
    if condition=="symbolic":
        first=mechanical(e)
        second=program(e)
    else:
        a,b=policy.evidence(turn,ks,policy.SYMMETRIC)
        first=mechanical(e) if condition=="legend" else int(a<0.)
        second=int(b<0.) if numeric is None else numeric
    pos=first^second
    options=e.legal()
    up=down=0
    for i,v in enumerate(zs):
        if v is None:continue
        if v==second:up|=1<<i
        else:down|=1<<i
    return Choice(options[pos],options[pos^1],down,up)


def build(b,part,rows):
    turns=list(map(public,rows))
    answers=policy.read_columns(b,turns,part,
           [(axis,v) for axis in policy.AXES for v in policy.SYMMETRIC[0]])
    variants={k:[] for k in BRANCHES}
    for t,ks in zip(turns,answers,strict=True):
        e=read(t)
        inputs=experts.observe(e)
        for condition in BRANCHES:
            variants[condition].append(vote(e,inputs,ks,condition,t))
    return variants


class Bundle:
    def __init__(self,rows,candidates):
        assert len(rows)==len(candidates)
        self.rows=rows
        self.candidates=candidates
        self.scored={}

    def charge(self,ledger,phase,mask):
        if mask not in self.scored:
            outcomes=[grade(r,c.decide(mask)) for r,c in zip(self.rows,self.candidates,strict=True)]
            value=Outcomes([x["hit"] for x in outcomes],[x["unsupported"] for x in outcomes])
            digest=checksum((mask,value.hit,value.harm))
            self.scored[mask]=value,digest
        v,digest=self.scored[mask]
        ledger.append(dict(phase=phase,mask=mask,count=len(self.rows),receipt=digest))
        assert sum(x["count"] for x in ledger)<=LIMIT
        return v


def bitrows(source):
    return int.from_bytes(bytes(_byte(source[i:i+8]) for i in range(0,len(source),8)),byteorder="little")


def _byte(values):
    return sum((int(x)<<i) for i,x in enumerate(values))


def fit_bits(base,singles,candidates,stencil):
    """Paired and unpaired selection use the exact same bit columns."""
    total=len(base.hit)
    assert len(candidates)==total and len(singles)==N and len(stencil)*4==total
    columns=[]
    positions=[4*j+i for j in stencil for i in range(4)]
    incumbent=bitrows([base.hit[i] for i in positions])
    for j,v in enumerate(singles):
        warranted=bitrows([bool(candidates[i].supports & (1<<j)) for i in positions])
        changes=bitrows([bool(candidates[i].changes & (1<<j)) for i in positions])
        scored=bitrows([v.hit[i] for i in positions])
        assert scored^incumbent==changes and not changes&warranted
        columns.append((scored^incumbent,warranted))
    return incumbent,columns


def packed(x,edge):
    return x&(x>>1)&(x>>2)&(x>>3)&edge


def combine(block,columns):
    changes=veto=mask=0
    for i in block:
        changes|=columns[i][0]
        veto|=columns[i][1]
        mask|=1<<i
    return changes&~veto,mask


def solve(old,columns,paired,n):
    edge=sum(1<<i for i in range(0,n,4))
    prior=packed(old,edge) if paired else old
    best=[]
    for width in DEPTH:
        rank=None
        for subset in itertools.combinations(range(N),width):
            moves,mask=combine(subset,columns)
            new=old^moves
            after=packed(new,edge) if paired else new
            obj=(after.bit_count()-prior.bit_count(),-(prior&~after).bit_count(),-moves.bit_count())
            # combinations() enumerates increasing indices. Keep the first tie.
            if rank is None or obj>rank:
                rank=obj
                winner=mask
        best.append((winner,rank))
    return best


def ranker(bank,seed,mode):
    ledger=[]
    paired=mode=="joint"
    def charge(stage,m):
        return bank[stage].charge(ledger,stage,m)
    x=charge("fit",0)
    singles=[charge("fit",1<<i) for i in range(N)]
    assert sum(r["count"] for r in ledger)==20480
    draw=random.Random(key("cover-bootstrap",seed)).choices(range(320),k=320)
    start,columns=fit_bits(x,singles,bank["fit"].candidates,draw)
    shortlist=solve(start,columns,paired,len(x.hit))
    tests=[]
    old=charge("screen",0)
    for mask,fit in shortlist:
        y=charge("screen",mask)
        tests.append(dict(mask=mask,fit=fit,change=rankinfo(old,y,paired),eligible=eligible(old,y)))
    pick=max(tests,key=lambda item:(item["eligible"],*best_key(item["change"])))
    proposal=pick["mask"]
    trial=audit(charge("confirm",0),charge("confirm",proposal))
    accepted=trial["accepted"] and pick["eligible"]
    final=proposal if accepted else 0
    assert sum(r["count"] for r in ledger)==LIMIT
    return dict(seed=seed,objective=mode,feedback=LIMIT,screen=tests,confirm=trial,approved=accepted,
                proposal=proposal,final=final,checks=decode(final),sample=draw,ledger=ledger)


def decode(mask):
    return [s for j,s in enumerate(experts.NAMES) if mask&(1<<j)]


def train(b):
    started=perf_counter()
    data={}
    for split in ("fit","screen","confirm"):
        rows=load(split)
        cols=build(b,split,rows)
        data[split]={k:Bundle(rows,v) for k,v in cols.items()}
    for branch in BRANCHES:
        refs={s:x[branch] for s,x in data.items()}
        for trial in SEEDS:
            for mode in MODES:
                doc=ranker(refs,trial,mode)
                doc.update(size=b,branch=branch,implementation=identity(__file__),experts=identity(experts.__file__))
                print(b,branch,mode,trial,doc["confirm"]["net"],doc["confirm"]["breaks"],
                      "approved",doc["approved"],decode(doc["proposal"]),flush=True)
                commit(output(b,branch,mode,trial),doc)
    print("CPU search seconds",round(perf_counter()-started,2),flush=True)


def recipes(b,branch):
    out={"anchor":0,"always":2**N-1}
    for t,m in itertools.product(SEEDS,MODES):
        doc=json.loads(output(b,branch,m,t).read_bytes())
        assert doc["size"]==b and doc["implementation"]==identity(__file__)
        assert doc["experts"]==identity(experts.__file__)
        out[f"{m}-{t}"]=doc["final"]
        out[f"before-{m}-{t}"]=doc["proposal"]
    return out


def report(b,split):
    if split=="test":
        from .seal import finished
        assert finished(b)
    rows=load(split)
    post=cached(b,split,"end")
    cols=build(b,split,rows)
    record={}
    for k,policies in cols.items():
        archive={}
        names=recipes(b,k)
        for mask in sorted(set(names.values())):
            choices=[c.decide(mask) for c in policies]
            result=summarize(rows,choices,post)
            archive[mask]=result
            print(split,b,k,mask,*[round(result["means"][f]*100,2) for f in
                  ("joint","hit","full","unsupported")],decode(mask),flush=True)
        record[k]=dict(keys=names,table={str(m):v for m,v in archive.items()})
    commit(ROOT/split/f"{b}.json",record)


def tests():
    # Check both polarity and all-four aggregation for random readers against
    # an independent reference. These draws are not research observations.
    rng=random.Random(75112)
    for n in (4,24,1280):
        gold=[rng.randrange(2) for _ in range(n)]
        rows=[]
        for i in range(n):
            p=rng.randrange(2)
            c=rng.randrange(2**N)
            v=rng.randrange(2**N)&~c
            rows.append(Choice(p,1-p,c,v))
        def score(mask):
            return Outcomes([int(row.decide(mask)==y) for row,y in zip(rows,gold,strict=True)],[0]*n)
        start,columns=fit_bits(score(0),[score(1<<i) for i in range(N)],rows,list(range(n//4)))
        for _ in range(300):
            trial=rng.sample(range(N),rng.randrange(N+1))
            moves,mask=combine(trial,columns)
            expected=score(mask).hit
            assert bitrows(expected)==start^moves
            assert packed(start^moves,sum(1<<i for i in range(0,n,4))).bit_count()==sum(
                    all(expected[q:q+4]) for q in range(0,n,4))
    print("Passed 900 logged assignment and cluster aggregation checks",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("test","dev","fit","checks"))
    p.add_argument("sizes",type=int,nargs="*")
    a=p.parse_args()
    assert all(b in (4,8) for b in a.sizes) and (a.sizes or a.phase=="checks")
    if a.phase=="checks":tests()
    for b in a.sizes:
        if a.phase=="fit":train(b)
        elif a.phase!="checks":report(b,a.phase)
