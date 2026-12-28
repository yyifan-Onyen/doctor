"""Finite-sample sensitivity to where a common final policy makes errors.

Each source i has m_i downstream inputs and an integer margin d_i.
A final error on ANY of them erases its entire contribution. Endpoints
are sharp when the downstream inputs are distinct and each admits both
a correct and an incorrect response. No distributional assumptions.
"""
from dataclasses import dataclass
from itertools import product
from math import comb
from collections import defaultdict

import numpy as np


@dataclass
class Endpoint:
    value: np.ndarray
    path: np.ndarray
    margin: np.ndarray
    multiplicity: np.ndarray

    def witness(self, count):
        """Return failures per source. Use its first j eligible inputs."""
        assert 0 <= count < len(self.value)
        result = np.zeros(len(self.margin), dtype=int)
        left = count
        for i in reversed(range(len(result))):
            j = int(self.path[i, left])
            assert 0 <= j <= min(left, self.multiplicity[i])
            result[i] = j
            left -= j
        assert left == 0 and int(result.sum()) == count
        assert self.margin[result == 0].sum() == self.value[count]
        return result


def integers(d, m):
    d, m = np.asarray(d), np.asarray(m)
    for x in (d, m):
        assert x.ndim == 1 and np.issubdtype(x.dtype, np.integer)
    assert d.shape == m.shape and d.size > 0
    assert m.min() >= 0 and m.max() <= 255
    assert sum(abs(int(v)) for v in d) < 10**8
    return d.astype(np.int64), m.astype(np.int64)


def endpoint(d, m, direction):
    """One exact integer recurrence for all budgets. direction +1 maximizes."""
    d, m = integers(d, m)
    assert direction in (-1, 1)
    trace = np.zeros((len(d), 1+int(m.sum())), dtype=np.uint8)
    values = np.zeros(1, dtype=np.int64)
    for i, (cost, n) in enumerate(zip(d, m, strict=True)):
        step = np.full(len(values)+n, -10**9, dtype=np.int64)
        step[:len(values)] = values + direction*cost
        for j in range(1, n+1):
            target = step[j:j+len(values)]
            trace[i, j:j+len(values)][values > target] = j
            np.maximum(target, values, out=target)
        assert step.min() > -10**9
        values = step
    assert values[0] == direction*d.sum()
    assert values[-1] == direction*d[m == 0].sum()
    return Endpoint(direction*values, trace, d, m)


def uniform(d, m):
    """Mean net score under uniformly placing exactly k failures."""
    d, m = integers(d, m)
    total = int(m.sum())
    k = np.arange(total+1)
    mean = np.zeros(len(k), dtype=float)
    for n in np.unique(m):
        p = np.ones(len(k), dtype=float)
        for j in range(n):
            p *= np.maximum(total-k-j, 0)/(total-j)
        mean += d[m == n].sum()*p
    return mean


def frontier(d, m):
    lo, hi = (endpoint(d, m, direction) for direction in (-1, 1))
    avg = uniform(d, m)
    assert (lo.value <= hi.value).all()
    assert (lo.value-1.e-9 <= avg).all() and (avg <= hi.value+1.e-9).all()
    return lo, hi, avg


def matched(d, m, errors, strata, direction):
    """Sharp bound conditional on the counts of incorrect individual replies.

    A second, nested bound moves a source's whole error pattern, preserving
    the empirical distribution of how many replies it misses within a cell.
    """
    d, m = integers(d, m)
    assert len(d) == len(strata) == len(errors) and direction in (-1, 1)
    ids = defaultdict(list)
    for i, key in enumerate(strata):
        ids[key].append(i)
    errors = np.asarray(errors)
    assert (errors >= 0).all() and (errors <= m).all()
    allocation = np.zeros(len(d), dtype=int)
    mapping = np.zeros(len(d), dtype=int)
    score = shuffled = 0
    for key, group in ids.items():
        n = m[group]
        assert n.min() == n.max()
        outcome = endpoint(d[group], n, direction)
        k = int(errors[group].sum())
        allocation[group] = outcome.witness(k)
        score += outcome.value[k]
        # Keep the largest signed differences, giving them clean completions.
        targets = sorted(group, key=lambda i: -direction*d[i])
        donors = sorted(group, key=lambda i: errors[i])
        mapping[targets] = donors
        shuffled += sum(d[i] for i,j in zip(targets, donors, strict=True) if errors[j] == 0)
        assert int(errors[donors].sum()) == k
        assert sum(errors[j] > 0 for j in donors) == sum(errors[i] > 0 for i in group)
    assert sorted(mapping) == list(range(len(d)))
    assert errors.sum() == allocation.sum()
    assert score == d[allocation == 0].sum()
    assert shuffled == d[errors[mapping] == 0].sum()
    assert direction*score >= direction*shuffled >= direction*d[errors == 0].sum()
    return dict(score=int(score), counts=allocation.tolist(),
                shuffled=int(shuffled), donors=mapping.tolist(), strata=len(ids))


def thresholds(d, m, lo, hi):
    """Earliest tie-or-worse and strict reversal relative to perfect closing.

    A strict favorable sign at k=0 is required. Check the prefix in which
    each new error can erase one more favorable source by direct sorting.
    """
    d, m = integers(d, m)
    s = int(np.sign(d.sum()))
    assert s
    values = lo.value if s > 0 else -hi.value
    gains = sorted((int(s*a) for a,n in zip(d,m,strict=True) if n and s*a>0), reverse=True)
    assert np.array_equal(values[:len(gains)+1],abs(d.sum())-np.cumsum([0]+gains))
    assert values.min() == abs(d.sum())-sum(gains)
    def first(condition):
        return int(np.flatnonzero(condition)[0]) if np.any(condition) else None
    return dict(sign=s, tie_or_worse=first(values <= 0), reverse=first(values < 0))


def tests():
    from itertools import permutations
    rng = np.random.default_rng(270883)
    cases = assignments = 0
    for n in range(1, 7):
        for _ in range(40):
            m = rng.integers(0, 4, size=n)
            d = rng.integers(-3, 4, size=n)
            lo, hi, avg = frontier(d, m)
            # Enumerate source counts, weighting each by the number of
            # assignments to the individual inputs. Includes all-zero m.
            scores = defaultdict(list)
            masses = defaultdict(int)
            for v in product(*(range(t+1) for t in m)):
                k = sum(v)
                value = int(d[np.asarray(v)==0].sum())
                weight = 1
                for cap, count in zip(m, v, strict=True):
                    weight *= comb(cap, count)
                scores[k].append(value)
                masses[k] += value*weight
                assignments += weight
            for k, entries in scores.items():
                assert lo.value[k] == min(entries) and hi.value[k] == max(entries)
                assert abs(avg[k]-masses[k]/comb(int(m.sum()), k)) < 1.e-10
                lo.witness(k)
                hi.witness(k)
            if d.sum():
                t = thresholds(d, m, lo, hi)
                for label, bound in [('tie_or_worse',0),('reverse',-1)]:
                    assert t[label] == min((k for k,v in scores.items()
                                           if min(t['sign']*a for a in v)<=bound), default=None)
            errors = np.array([rng.integers(v+1) for v in m])
            perms = [d[errors[list(p)]==0].sum() for p in permutations(range(n))
                     if (m == m[list(p)]).all()]
            for side in (-1, 1):
                out = matched(d, m, errors, m.tolist(), side)
                assert out['shuffled'] == (max if side > 0 else min)(perms)
            cases += 1
    print(cases, "small frontiers,", assignments, "placements and all admissible permutations passed")


if __name__ == "__main__":
    tests()

