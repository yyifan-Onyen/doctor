"""Choose a next reading from past observations without altering a decision.

A ticket gives two logits, under the two name assignments, at their joint
token cost. The decision depends on their signed, capped contrast. The
schedule may use only a coarse description of scores already obtained.

The optimization uses *no outcome labels*. For a set of opened tickets,
every example unresolved after opening that set was unresolved on every
subset. Thus we can sum costs over the same training matrix at each state,
regardless of the order by which an unresolved item reached the state.
"""

from dataclasses import dataclass
from itertools import combinations, permutations, product
import math

import numpy as np

RADIUS=2.
TOL=1e-8
BINS=4


def bucket(value):
    # 0…3, separating sign and whether half the allowed swing was observed.
    return int(value>=-1.)+int(value>=0.)+int(value>=1.)


def closed(z, left):
    """At zero we favor the first mention. Always read through numerical ties."""
    return not left or abs(z)>left*RADIUS+TOL


def orderings(k):
    return list(permutations(range(k)))


def policy_key(d, available):
    assert len(d)==available
    return "/".join("*" if score is None else str(bucket(score)) for score in d)


def partial(initial,d):
    # Fixed summation order for bit-equivalence across all opening schedules.
    return math.fsum([initial]+[float(t) for t in d if t is not None])


def choose(d,initial,table):
    left=d.count(None)
    z=partial(initial,d)
    if closed(z,left):
        return None
    if isinstance(table,tuple):
        return next(j for j in table if d[j] is None)
    key=policy_key(d,len(d))
    i=table.get(key)
    if i is None:
        i=next(j for j in table["backoff"] if d[j] is None)
    assert d[i] is None
    return i


@dataclass
class Bill:
    value:float
    path:tuple
    tokens:int


def route(initial,score,cost,table):
    d=[None]*len(score)
    order=[]
    while True:
        j=choose(d,initial,table)
        if j is None:break
        d[j]=float(score[j])
        order.append(j)
    v=partial(initial,d)
    assert (v<0)==(partial(initial,score)<0)
    return Bill(v,tuple(order),int(sum(cost[j] for j in order)))


def subsets(n):
    for j in range(n+1):
        yield from combinations(range(n),j)


def unresolved(start,score):
    """Bitmask-indexed need for one further observation, for every training row."""
    r,k=score.shape
    assert start.shape==(r,) and np.abs(score).max()<=RADIUS
    mem={}
    for seen in subsets(k):
        bits=sum(1<<j for j in seen)
        mem[bits]=np.array([not closed(partial(f,[x[j] for j in seen]),k-len(seen))
                            for f,x in zip(start,score,strict=True)])
        for j in seen:
            assert not (mem[bits]&~mem[bits^(1<<j)]).any()
    return mem


def fixed(need,cost):
    """Best fixed order, with the same stopping test as the adaptive policy."""
    k=cost.shape[1]
    out={(): (0,())}
    for seen in subsets(k):
        if not seen:continue
        cand=[]
        for j in seen:
            prev=tuple(i for i in seen if i!=j)
            m=sum(1<<i for i in prev)
            c,order=out[prev]
            cand.append((c+int(np.sum(cost[need[m],j])),(*order,j)))
        out[seen]=min(cand)
    return out[tuple(range(k))]


def fit(start,score,cost):
    """Minimize the ex post training bill over an adaptive policy class.

    Each ordered history has exactly one reachable next query. Binning
    affects only query choice, never sign determination. Full sums and
    partial sums use the continuous scores.
    """
    n,k=score.shape
    assert cost.shape==(n,k) and np.issubdtype(cost.dtype,np.integer)
    assert cost.min()>0 and n>0
    need=unresolved(start,score)
    fcost,forder=fixed(need,cost)
    code=np.vectorize(bucket,otypes=[int])(score)
    tree={"backoff":list(forder)}
    root=tuple([-1]*k)
    memory={}
    def visit(state,visible):
        if state in memory:
            return memory[state]
        mask=sum(1<<j for j,c in enumerate(state) if c>=0)
        visible=visible[need[mask][visible]]
        if not len(visible):
            memory[state]=0
            return 0
        offers=[]
        for j,c in enumerate(state):
            if c!=-1:continue
            charge=int(cost[visible,j].sum())
            for q in range(BINS):
                rows=visible[code[visible,j]==q]
                if len(rows):
                    charge+=visit((*state[:j],q,*state[j+1:]),rows)
            offers.append((charge,j))
        answer,next_read=min(offers)
        tree["/".join(str(a) if a>=0 else "*" for a in state)]=next_read
        memory[state]=answer
        return answer

    adaptive=visit(root,np.arange(n))
    assert adaptive<=fcost
    return dict(table=tree,cost=adaptive,static=fcost,visited=len(memory),size=n)


def oracle(initial,score,cost):
    """Cheapest decisive subset on this particular realization, knowing the scores."""
    k=len(score)
    best=None
    for seen in subsets(k):
        z=partial(initial,[score[j] for j in seen])
        if closed(z,k-len(seen)):
            assert (z<0)==(partial(initial,score)<0)
            bill=(sum(int(cost[j]) for j in seen),len(seen))
            if best is None or best>bill:best=bill
    return best


def exhaustive(start,score,cost):
    """Independent small-instance check by enumerating reading trees."""
    n,k=score.shape
    def rec(pending,seen):
        # A complete enumeration at each node, with no memoization.
        pending=[i for i in pending if not closed(math.fsum([start[i]]+[score[i,j] for j in seen]),k-len(seen))]
        if not pending:return 0
        offers=[]
        for j in set(range(k))-set(seen):
            result=sum(int(cost[i,j]) for i in pending)
            for q in range(BINS):
                rows=[i for i in pending if bucket(score[i,j])==q]
                result+=rec(rows,(*seen,j))
            offers.append(result)
        return min(offers)
    return rec(list(range(n)),())


def tests():
    rng=np.random.default_rng(190312)
    ncases=0
    for k in (1,2,3,4):
        for i in range(12):
            start=rng.choice([-3.2,0.,.5,1.,1.8,4.,5.,-2.,-6.],size=14)
            score=rng.choice([-2.,-1.,-.5,0.,.5,1.,2.],size=(len(start),k))
            cost=rng.integers(1,20,size=score.shape)
            report=fit(start,score,cost)
            def totals(tree):
                return sum(route(z,x,t,tree).tokens for z,x,t in zip(start,score,cost,strict=True))
            assert totals(report["table"])==report["cost"]==exhaustive(start,score,cost)
            assert min(totals(tree)for tree in orderings(k))==report["static"]
            assert totals(tuple(report["table"]["backoff"]))==report["static"]
            for z,x,t in zip(start,score,cost,strict=True):
                assert min(route(z,x,t,tree).tokens for tree in orderings(k))==oracle(z,x,t)[0]
                ncases+=1
    # Every strict early exit is safe even at a corner of the score box.
    for n in range(5):
        for z in (-10.,-8.,-2.,-1.e-11,0.,1.e-11,2.,8.,10.):
            for completion in product((-RADIUS,RADIUS),repeat=n):
                if closed(z,n):
                    assert (z<0)==(partial(z,completion)<0)
    print(ncases,"training examples, 48 adaptive trees, every fixed order and all corners passed")


if __name__=="__main__":
    tests()

