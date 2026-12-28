"""Search local checks using signed errors on linked or crossed wordings.

There are no factor labels. A paid bit orients the product of two frozen
readers on a legal decision. A policy has at most six binary calls at test.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from time import perf_counter
import argparse
import json
import random

import numpy as np

from . import fusion, margins, orbit, policy
from .engine import RUN, cached, checksum, identity
from .infer import key
from .make import load
from .record import grade, public, read
from .search import SEEDS, LIMIT, Outcomes, audit, eligible
from .seal import commit
from .strong_rules import comparative

ROOT = RUN / "product"
MODES = ("turn", "four", "cross")
WIDTHS = (2, 3, 4, 5, 6)
ORIGIN = ((0,), (0,), False)
NKEY = 1+len(fusion.KEYS)
NSTORY = margins.COUNT


def groups(n, k):
    return tuple(combinations(range(n), k))


def all_widths():
    for width in WIDTHS:
        for k in range(1, 4):
            if 1 <= width-k <= 5:
                yield width, groups(NKEY, k), groups(NSTORY, width-k)


def filename(b, mode, t):
    return ROOT / str(b) / f"{mode}-{t}.json"


def canonical(recipe):
    a,b,f = recipe
    result = (tuple(a),tuple(b),bool(f))
    assert len(result[0])+len(result[1]) in WIDTHS
    assert 1<=len(a)<=3 and 1<=len(b)<=5
    return result


def pool(x, groups):
    """Average columns, using the first reading for an exact tie."""
    assert x.ndim == 2 and groups and np.isfinite(x).all()
    indices = np.asarray(groups)
    total = x[:,indices[:,0]].T.copy()
    first = np.sign(total)
    for j in range(1,indices.shape[1]):
        total += x[:,indices[:,j]].T
    # A tie carries negligible confidence but has a deterministic sign.
    out = np.where(total!=0., total/indices.shape[1], first*1.e-15)
    assert np.all(out!=0.)
    return out


@dataclass(frozen=True)
class Readings:
    key: np.ndarray
    account: np.ndarray
    numbers: np.ndarray

    def components(self, spec):
        left,right,resolve = canonical(spec)
        x = pool(self.key, [left])[0]
        y = pool(self.account, [right])[0]
        if resolve:
            y = np.where(self.numbers!=0.,self.numbers,y)
        return x,y

    def positions(self, spec):
        a,b = self.components(spec)
        return (a*b<0).astype(np.int8)


def observe(b, name, turns):
    ks = policy.read_columns(b,turns,name,[("key","index")])
    parts = [[r["key","index"] for r in ks]]
    for tag in fusion.KEYS:
        col = cached(b,name,"check-"+tag)
        parts.append([fusion.key_check(t,tag).value(o["score"]) for t,o in zip(turns,col,strict=True)])
    matrix = margins.observe(b,turns,name)
    rows = [[v[j] for j in range(NSTORY)] for v in matrix]
    values = [comparative(read(t)) for t in turns]
    numeric = [0. if x is None else 1.-2*x for x in values]
    data = Readings(np.asarray(parts).T.copy(),np.asarray(rows),np.asarray(numeric))
    assert data.key.shape==(len(turns),NKEY) and data.account.shape==(len(turns),NSTORY)
    return data


def actions(turns, positions):
    return [read(t).legal()[int(i)] for t,i in zip(turns,positions,strict=True)]


class Tasks:
    """Calls to the environment are exposed only by charge()."""
    def __init__(self,b,split):
        self.data = load(split)
        self.phase = split
        self.turns = list(map(public,self.data))
        self.views = observe(b,split,self.turns)
        self.answers = {}

    def charge(self,spec,ledger):
        spec = canonical(spec)
        if spec not in self.answers:
            hyp = self.views.positions(spec)
            choices = actions(self.turns,hyp)
            outcomes = [grade(r,y) for r,y in zip(self.data,choices,strict=True)]
            h = [o["hit"] for o in outcomes]
            c = [o["unsupported"] for o in outcomes]
            stamp = checksum([spec,h,c])
            self.answers[spec] = Outcomes(h,c), stamp, hyp
        result,stamp,positions = self.answers[spec]
        ledger.append(dict(phase=self.phase,cfg=spec,n=len(positions),receipt=stamp))
        assert sum(o["n"] for o in ledger) <= LIMIT
        # The only supervised quantity passed on to the ranking routine.
        y = (1-2*positions)*(2*np.asarray(result.hit)-1)
        assert np.all(np.abs(y)==1)
        return result,y


def summarize_margins(a,b,y,weights):
    """Return number correct then total oriented margin per objective and order.

    a and b are products of public local readings only. The turn objective
    never mixes multiple rows before computing the hit or the margin.
    """
    assert a.ndim==1 and b.ndim==2 and len(a)==b.shape[1]==len(y)
    assert weights.shape[1]*4 == len(y)
    z=a*y
    direct = b*z
    def weighted(v,w):
        hits=np.einsum("lj,tj->lt",v>0,w,optimize=False)
        tie=np.einsum("lj,tj->lt",v,w,optimize=False)
        return hits,tie
    turn = weighted(direct,np.repeat(weights,4,axis=1))
    nominal = direct.reshape(len(b),-1,4).min(-1)
    four = weighted(nominal,weights)
    # Alternative wording with an unchanged factual state.
    rev = np.arange(len(z))^1
    more = (b[:,rev]*z).reshape(len(b),-1,4).min(-1)
    crossed = weighted(np.minimum(more,nominal),weights)
    return dict(zip(MODES,(turn,four,crossed),strict=True))


def fit_scores(readings, y, weights):
    """Best combination for each fixed inference budget, by exhaustive search."""
    order = {}
    total = 0
    for width, keys, stories in all_widths():
        # Work on bounded blocks so memory is independent of the search space size.
        xa = pool(readings.key, keys)
        for start in range(0,len(stories),384):
            block = stories[start:start+384]
            raw = pool(readings.account, block)
            for numeric in (False,True):
                xb = np.where(readings.numbers!=0., readings.numbers, raw) if numeric else raw
                for spec_a,a in zip(keys,xa,strict=True):
                    scores = summarize_margins(a,xb,y,weights)
                    total += len(xb)
                    for mode,(hits,margins_) in scores.items():
                        for j in range(len(weights)):
                            successful = hits[:,j]
                            maximum = int(successful.max())
                            idx = int(np.argmax(np.where(successful==maximum,margins_[:,j],-np.inf)))
                            rank = maximum,float(margins_[idx,j])
                            q = (mode,j,width)
                            if q not in order or rank > order[q][0]:
                                order[q] = rank,(spec_a,block[idx],numeric)
    assert len(order)==len(MODES)*len(WIDTHS)*len(weights)
    return order,total


def score(readings,spec,y,mode):
    a,b = readings.components(spec)
    mask = np.ones((1,len(a)//4),dtype=np.int64)
    hit,quality = summarize_margins(a,b[None,:],y,mask)[mode]
    return int(hit[0,0]),float(quality[0,0])


def shortlist(taskset,ledger,mode,short):
    base,_ = taskset["screen"].charge(ORIGIN,ledger)
    table = []
    for rank,spec in short:
        row,y = taskset["screen"].charge(spec,ledger)
        table.append(dict(eligible=eligible(base,row),recipe=spec,train=rank,
                          score=score(taskset["screen"].views,spec,y,mode)))
    winner = max(table,key=lambda q:(q["eligible"],q["score"]))
    selected = winner["recipe"]
    before,_ = taskset["confirm"].charge(ORIGIN,ledger)
    after,_ = taskset["confirm"].charge(selected,ledger)
    check = audit(before,after)
    final = selected if check["accepted"] and winner["eligible"] else ORIGIN
    assert sum(x["n"] for x in ledger)==LIMIT
    return dict(candidates=table,candidate=selected,audit=check,final=final,feedback=LIMIT,ledger=ledger)


def survey(task):
    receipt = []
    label = None
    for j in range(NSTORY):
        _,signs = task.charge(((j%NKEY,),(j,),False),receipt)
        if label is None:
            label = signs
        else:
            assert np.array_equal(signs,label)
    assert len(receipt)==16 and sum(z["n"] for z in receipt)==20480
    return receipt,label


def run(b):
    start = perf_counter()
    tasks = {p:Tasks(b,p) for p in ("fit","screen","confirm")}
    rows = tasks["fit"].views
    draws = [random.Random(key("product-resample",t)).choices(range(320),k=320) for t in SEEDS]
    weights = np.asarray([np.bincount(d,minlength=320) for d in draws],dtype=np.int64)
    receipt,y = survey(tasks["fit"])
    selection,total = fit_scores(rows,y,weights)
    print(b,total,"candidates per objective",perf_counter()-start,"s",flush=True)
    for mode in MODES:
        for j,t in enumerate(SEEDS):
            shortlist_ = [selection[mode,j,width] for width in WIDTHS]
            result = shortlist(tasks,receipt.copy(),mode,shortlist_)
            obj = result|dict(size=b,seed=t,objective=mode,evaluated=total,bootstrap=draws[j],
                              implementation=identity(__file__))
            commit(filename(b,mode,t),obj)
            print(b,mode,t,result["candidate"],result["audit"],flush=True)


def recipes(b):
    found = {}
    for mode,t in product(MODES,SEEDS):
        doc = json.loads(filename(b,mode,t).read_text())
        assert doc["implementation"]==identity(__file__) and doc["feedback"]==LIMIT
        for stage in ("candidate","final"):
            found[f"{mode}-{stage}-{t}"] = canonical(doc[stage])
    return found


def crossed(rows, decisions, readings, recipe):
    """On the actual calls, verify that four paid actions suffice to score 16."""
    summary = orbit.summary(rows,decisions)
    idx = np.arange(len(rows)).reshape(-1,16)[:,:4].reshape(-1)
    a,b = readings.components(recipe)
    # Demand exact passage-local equivariance in the saved outputs.
    for axis,x in zip(("keybit","accountbit"),(a,b),strict=True):
        reduced = {}
        word = "variant" if axis=="keybit" else "wording"
        for j,r in enumerate(rows):
            key_ = r["source"],r[word]
            value = float(x[j])*(1-2*r[axis])
            assert reduced.setdefault(key_,value)==value, (axis,key_)
    actual = (a[idx]*b[idx]<0).astype(int)
    h = np.array([grade(rows[i],decisions[i])["hit"] for i in idx])
    y = (1-2*actual)*(2*h-1)
    direct = y*a[idx]*b[idx]
    swapped = y*a[idx]*b[idx^1]
    expected = np.minimum(direct,swapped).reshape(-1,4).min(1)>0
    truth = [z["all16"] for z in summary["groups"]]
    assert expected.tolist()==truth and all(z["responsive"] and z["stable"] for z in summary["groups"])
    return summary


def report(b,part):
    from .measure import summarize
    if part=="test":
        from .seal import finished
        finished(b)
    small = load(part)
    more = orbit.dataset(part)
    ts = list(map(public,small))
    extended = list(map(public,more))
    first = observe(b,part,ts)
    expanded = observe(b,part+"-orbit",extended)
    end = cached(b,part,"end")
    @lru_cache(None)
    def table(recipe):
        dec = actions(ts,first.positions(recipe))
        results = summarize(small,dec,end)
        other = actions(extended,expanded.positions(recipe))
        curve = crossed(more,other,expanded,recipe)
        # Identical prompts can experience small numerical variation across
        # independent GPU batches. Report the discrepancy for the overlap.
        anchor = [x for j,x in enumerate(other) if j%16<4]
        return dict(main=results,expanded=curve,
                    mismatch=sum(x!=y for x,y in zip(dec,anchor,strict=True)))
    items = recipes(b)
    items["anchor"] = ORIGIN
    for label,spec in items.items():
        data = table(spec)
        commit(ROOT/part/str(b)/(label+".json"),dict(recipe=spec,**data))
        print(part,b,label,data["mismatch"], *(round(data[f]["means"][q]*100,2) for f,q in
              (("main","joint"),("main","full"),("expanded","all16"))),flush=True)


def tests():
    g=np.random.default_rng(51)
    n=32
    raw = Readings(g.uniform(-1,1,(n,NKEY)),g.uniform(-1,1,(n,NSTORY)),g.choice([0.,1.,-1.],n))
    y = np.repeat(g.choice([-1,1],n//2),2)
    idx = g.integers(0,n//4,size=(3,n//4))
    weights=np.asarray([np.bincount(w,minlength=n//4) for w in idx])
    winners,total=fit_scores(raw,y,weights)
    assert total==90832,total
    for (mode,j,width),(value,recipe) in winners.items():
        a,b=raw.components(recipe)
        assert sum(map(len,recipe[:2]))==width
        numbers=[]
        for k in idx[j]:
            within=[a[q]*b[q]*y[q] for q in range(4*k,4*k+4)]
            outside=[a[q]*b[q^1]*y[q] for q in range(4*k,4*k+4)]
            expanded=within if mode=="turn" else [min(within if mode=="four" else within+outside)]
            numbers.extend(expanded)
        assert value[0]==sum(x>0 for x in numbers) and abs(value[1]-sum(numbers))<1.e-11
    print(total,"local programs. Independent signed product checks passed.")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["fit","dev","test","checks"])
    p.add_argument("b",nargs="*",type=int,default=[4,8])
    args=p.parse_args()
    if args.stage=="checks":
        tests()
    else:
        for b in args.b:
            if args.stage=="fit":
                run(b)
            else:
                report(b,args.stage)
