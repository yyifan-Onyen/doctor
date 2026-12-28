"""Shared changes of a reference across two fixed evaluations.

All quantities passed to the solver are whole counts. Each row permits
choosing at most one pair of effects. Skipping always costs zero.
"""
from collections import Counter
from itertools import chain, product
import math
import random

import numpy as np


def frontier(points):
    """Retain the maximal outcomes under the product order."""
    prev = None
    rows = []
    for x, y in sorted(set(points), reverse=True):
        if prev is None or y > prev:
            rows.append((int(x), int(y)))
            prev = y
    return tuple(rows)


def single(moves, target, maximum):
    """Smallest number of rows that can change a weak inequality."""
    if target <= 0:
        return 0
    for k, x in enumerate(sorted(moves, reverse=True)[:maximum], 1):
        if x <= 0:
            break
        target -= x
        if target <= 0:
            return k
    return None


def dual_lower(rows, target, maximum):
    """Each nonnegative combination is necessary, even for negative moves."""
    bound = 0
    groups = Counter(rows)
    for a, b in [(0,1), (1,0), (1,1), (1,2), (2,1), (3,1), (1,3), (2,3), (3,2)]:
        threshold = a*target[0]+b*target[1]
        moves = chain.from_iterable(
            [max(a*x+b*y for x, y in opt)]*n for opt, n in groups.items()
        )
        test = single(moves, threshold, maximum)
        if test is None:
            return None
        bound = max(bound, test)
    return bound


def bounded(rows, target, lower, cap):
    """Maximize second effect for every exact (cardinality, first effect).

    The large negative sentinel need not be absorbing. Its magnitude exceeds
    any possible accumulation and any threshold. Each source reads only the
    array from before the source, so mutually exclusive moves cannot combine.
    """
    w = max(abs(x) for opt in rows for x, _ in opt)
    v = max(abs(y) for opt in rows for _, y in opt)
    center = cap*w
    width = 2*center+1
    invalid = -1-abs(target[1])-v*len(rows)
    assert invalid > -2**30 and abs(target[1]) < 2**30
    if target[0] > center:
        return None
    dp = np.full((cap+1, width), invalid, dtype=np.int32)
    dp[0, center] = 0
    lo = max(0, center+target[0])
    for j, options in enumerate(rows):
        h = min(j+1, cap)
        prior = dp[:h].copy()
        for x, y in options:
            old = prior[:,max(0,-x):width-max(0,x)]
            new = dp[1:h+1,max(0,x):width-max(0,-x)]
            np.maximum(new, old+y, out=new)
        if h>=lower and dp[lower,lo:].max() >= target[1]:
            return lower
    ok = np.flatnonzero(dp[:,lo:].max(axis=1) >= target[1])
    if not ok.size:
        return None
    assert int(ok[0])>=lower
    return int(ok[0])


def simultaneous(sources, target, maximum=None):
    """Minimum number of shared changed sources. No feasible set gives None."""
    maximum = len(sources) if maximum is None else maximum
    assert 0<=maximum<=len(sources) and len(target)==2
    assert all(int(z)==z for z in target)
    if max(target)<=0:
        return 0
    # Skip a costly (0,0) even if it is Pareto optimal and eliminate rows
    # where skipping is at least as good as making any change.
    choices = [tuple(p for p in frontier([(0,0), *row]) if p!=(0,0)) for row in sources]
    rows = [r for r in choices if r]
    rows.sort(key=lambda r: max(x+y for x,y in r), reverse=True)
    maximum = min(maximum, len(rows))
    if not maximum:
        return None
    lower = dual_lower(rows, target, maximum)
    if lower is None:
        return None
    assert 1<=lower<=maximum
    cap = lower
    while True:
        answer = bounded(rows, target, lower, cap)
        if answer is not None or cap==maximum:
            return answer
        lower, cap = cap+1, min(maximum, 2*cap)


def query(rows, targets, maximum=None):
    maximum = len(rows) if maximum is None else maximum
    marginal = [single([max(v[j] for v in r) for r in rows], targets[j], maximum)
                for j in range(2)]
    k = simultaneous(rows, targets, maximum)
    if k is not None:
        assert all(x is not None and x<=k for x in marginal)
    return {"4":marginal[0], "8":marginal[1], "both":k}


def confirm(rows, totals):
    """Fix a minimum subset at its original labels, leaving every other
    source free to take any allowed interpretation. Require both gaps > 0.
    """
    reductions = [[tuple(max(0, max(p[j] for p in opt)) for j in range(2))]
                  for opt in rows]
    req = tuple(1-int(totals[j])+sum(r[0][j] for r in reductions) for j in range(2))
    return query(reductions, req)


def brute(options, target, cap):
    best = math.inf
    for steps in product(*[[None, *r] for r in options]):
        chosen = [d for d in steps if d is not None]
        if len(chosen) <= cap and all(sum(x[j] for x in chosen) >= target[j] for j in range(2)):
            best = min(best,len(chosen))
    return None if math.isinf(best) else best


def test():
    rng = random.Random(423194)
    cases = 0
    for n in range(1,7):
        for _ in range(140):
            rows = [[(rng.randrange(-6,7),rng.randrange(-6,7)) for _ in range(rng.randrange(1,4))]
                    for _ in range(n)]
            target = (rng.randrange(-5,4*n+1), rng.randrange(-5,4*n+1))
            cap = rng.randrange(n+1)
            got = simultaneous(rows, target, cap)
            assert got == brute(rows,target,cap), (rows,target,cap,got)
            cases += 1
    # A solution may require taking a negative effect in one dimension.
    assert simultaneous([[(1,-1)], [(-1,5)], [(1,0)]],(1,2)) == 3
    assert simultaneous([[(0,3),(3,0)]],(2,2)) is None
    assert simultaneous([[(0,3)],[(0,3)]],(-1,5)) == 2
    assert query([[(3,0)],[(0,3)]],(3,3),1) == {"4":1,"8":1,"both":None}
    assert confirm([[(2,0)],[(0,2)]],(1,1))["both"] == 2
    assert confirm([[(0,0)]],(1,1))["both"] == 0
    assert confirm([[(0,0)]],(0,1))["both"] is None
    print("Checked against exhaustive enumeration",cases,flush=True)


if __name__=="__main__":
    test()
