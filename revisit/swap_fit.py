"""One terminal action bit supervises a direction in a frozen reader.

The primary features are odd under renaming the two marks in one account.
An optional intercept-free update corrects the part of the name contrast
that the language model already reads out at its vocabulary projection.
The solver sees examples in a public, hash-based order. Only the separate
evaluation function sees gold decisions, kinds or a split's row order.
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from . import public_links as links, swap_state as state
from .engine import checksum
from .heuristics import mechanical
from .record import public, read, grade
from .strong_rules import comparative

RIDGE = .001
FULL = (1, 2, 3, 4, 5)
FIRST = (0,)
LAST = (5,)
POOLS = {"small": ("fit",), "full": ("fit", "screen", "confirm")}


def sign(t):
    e = read(t)
    return e.marker_order("account")[0] ^ mechanical(e)


def choose(t, first, numeric=True):
    e = read(t)
    if numeric:
        n = comparative(e)
        if n is not None:
            return e.legal()[mechanical(e) ^ n]
    return e.legal()[sign(t) ^ int(first < 0)]


@lru_cache(maxsize=6)
def acquire(part, propagated=True):
    """Invert one terminal reward. With links, use one reward per source.

    A restatement preserves the correct object and its opposite exchanges
    it. Normalize each inferred object by the key and local account order.
    We save every charged training example, action and feedback bit.
    """
    turns, issue = links.interface(part)
    known = links.cluster(turns[::-1])
    supervision, ledger = {}, []
    for t in sorted(turns, key=links.name):
        if t in supervision:
            continue
        a = choose(t, 1, numeric=False)
        bit = issue(t, a)
        ledger.append((links.name(t), a, bit))
        correct = sign(t) ^ (1-bit)
        others = known[t].source if propagated else (t,)
        for u in others:
            target = correct ^ int(u != t and u != known[t].restatement)
            supervision[u] = 1-2*(target ^ sign(u))
    assert len(supervision) == len(turns) == len(ledger)*(4 if propagated else 1)
    return supervision, ledger


def normalized(x):
    size = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(1.e-12, size)


def channel(h, axis, depths):
    assert axis in ("first", "second", "odd", "even", "centered")
    v = h[:, :, depths, :].astype(np.float64)
    if axis == "first":
        x = v[:, 0]
    elif axis == "second":
        x = -v[:, 1]
    elif axis == "even":
        x = v[:, 0] + v[:, 1]
    elif axis == "centered":
        x = normalized(v[:, 0]) - normalized(v[:, 1])
    else:
        x = v[:, 0] - v[:, 1]
    x = normalized(x)
    return x.reshape(len(v), -1) / math.sqrt(len(depths))


def margins(score):
    # The derivative under a label swap in the first mention's coordinates.
    return (score[:, 0].astype(float) - score[:, 1]) * .5


@dataclass(frozen=True)
class Recipe:
    styles: tuple = ("question",)
    axis: str = "odd"
    depths: tuple = FULL
    anchor: float = 0.
    tilt: float = 4.
    penalty: float = RIDGE
    pool: str = "small"
    propagated: bool = True

    def __post_init__(self):
        assert self.styles and len(set(self.styles)) == len(self.styles)
        assert set(self.styles).issubset(state.STYLES)
        assert self.pool in POOLS and self.penalty > 0 and self.tilt >= 0
        assert self.anchor >= 0 and (self.propagated or self.tilt == 0)

    def compute(self, h, score):
        x = channel(h, self.axis, self.depths)
        return x / math.sqrt(len(self.styles)), self.anchor*margins(score)/len(self.styles)


def criterion(w, x, offset, tilt, penalty):
    z = x@w + offset
    logloss = np.logaddexp(0., -z)
    if tilt > 0:
        # There are two distinct wordings per source. Each occurs twice
        # with identical normalized labels, even if the key is exchanged.
        pairs = tilt * logloss.reshape(-1, 2)
        den = logsumexp(pairs, axis=1)
        value = (den.mean()-math.log(2.))/tilt
        rates = np.exp(pairs-den[:, None]).ravel()/len(den)
    else:
        value, rates = logloss.mean(), 1./len(logloss)
    return value + .5*penalty*(w@w), (-(rates*expit(-z)) @ x) + penalty*w


def solve(gram, label, base, recipe):
    # A single linear estimator. A thin eigensystem avoids optimizing in
    # the much larger hidden dimension. Store the deployable primal below.
    assert np.max(abs(gram-gram.T)) < 1.e-9 and np.all(np.abs(label) == 1)
    vals, vectors = np.linalg.eigh(gram)
    assert vals[0] > -1.e-7
    keep = vals > 1.e-11
    u = vectors[:, keep]
    d = np.sqrt(vals[keep])
    x = (u*d)*label[:, None]
    args = (x, base*label, recipe.tilt, recipe.penalty)
    out = minimize(criterion, np.zeros(len(d)), args=args, method="L-BFGS-B",
                   jac=True, options=dict(gtol=1.e-9, ftol=1.e-14, maxiter=500))
    residual = np.max(abs(out.jac))
    dual = u@(out.x/d)
    assert out.success and residual < 1.e-5, (out.message, residual)
    assert np.allclose(gram @ dual + base, label*(x@out.x) + base, atol=1.e-7)
    return dual, dict(rank=int(keep.sum()), iterations=out.nit,
                      loss=float(out.fun), residual=float(residual))


@lru_cache(maxsize=4)
def fitting(parts, propagated):
    # Source relations are required only for pair propagation and tilted
    # risk. For independent training, retain all paid duplicate responses.
    ledger, ticks, labels = [], [], []
    start = 0
    for part in parts:
        inputs = [public(r) for r in state.corpus(part)]
        supervis, calls = acquire(part, propagated)
        key = {text: j+start for j, text in enumerate(state.index(part)[0])}
        ledger += calls
        if propagated:
            groups = links.cluster(inputs[::-1])
            for a in sorted({c.source[0] for c in groups.values()}, key=links.name):
                b = groups[a].restatement
                for t in (a, b):
                    assert supervis[t] == supervis[groups[t].opposite]
                    assert state.canon(t) == state.canon(groups[t].opposite)
                    ticks.append(key[state.canon(t)])
                    labels.append(supervis[t])
        else:
            for t in sorted(inputs, key=links.name):
                ticks.append(key[state.canon(t)])
                labels.append(supervis[t])
        start += len(key)
    assert len(ledger) == len(labels)//(2 if propagated else 1)
    assert sorted(ticks) == sorted(list(range(start))*(1 if propagated else 2))
    return np.array(ticks), np.array(labels, dtype=float), ledger


def matrix(size, parts, recipe, style):
    reps = []
    scores = []
    for part in parts:
        h, score, *rest = state.collect(size, part, style)
        x, m = recipe.compute(h, score)
        reps.append(x)
        scores.append(m)
    return np.vstack(reps), np.hstack(scores)


@dataclass
class Reader:
    size: int
    recipe: Recipe
    weights: dict
    details: dict

    @classmethod
    def train(cls, size, recipe):
        parts = POOLS[recipe.pool]
        order, label, ledger = fitting(parts, recipe.propagated)
        kernel = 0.
        offset = 0.
        for s in recipe.styles:
            x, m = matrix(size, parts, recipe, s)
            kernel += x@x.T
            offset += m
            del x
        g = kernel[np.ix_(order, order)]
        beta, data = solve(g, label, offset[order], recipe)
        primal = {}
        pred = np.zeros(len(kernel))
        coeffs = np.bincount(order, weights=beta, minlength=len(kernel))
        for s in recipe.styles:
            x, _ = matrix(size, parts, recipe, s)
            primal[s] = coeffs@x
            pred += x@primal[s]
            del x
        assert np.max(abs(g@beta-pred[order])) < 1.e-7
        return cls(size, recipe, primal, dict(**data, n=len(ledger), ledger=checksum(ledger),
                                            norm=float(sum(w@w for w in primal.values()))))

    def decision(self, part):
        value = 0.
        for s in self.recipe.styles:
            h, value_, _, inv, _ = state.collect(self.size, part, s)
            x, offset = self.recipe.compute(h, value_)
            value += (x @ self.weights[s] + offset)[inv]
        return value


def score(part, actions):
    rows = state.corpus(part)
    outcomes = [grade(r, int(a)) for r, a in zip(rows, actions, strict=True)]
    y = np.array([g["hit"] for g in outcomes]).reshape(-1, 4)
    k = np.array([r["kind"] for r in rows[::4]])
    joint = y.min(1)
    rates = {field: np.mean([g[field] for g in outcomes], dtype=np.float64).item()
             for field in ("hit", "unsupported", "overask", "early")}
    return dict(joint=float(joint.mean()), **rates,
                by_kind={str(t): float(np.mean(joint[k == t])) for t in sorted(set(k))})


def assess(part, values, numeric=True):
    actions = [choose(public(r), v, numeric) for r, v in zip(state.corpus(part), values, strict=True)]
    return score(part, actions)


def test_fit():
    for part in POOLS["full"]:
        inferred, calls = acquire(part)
        direct, paid = acquire(part, False)
        assert inferred == direct and 4*len(calls) == len(paid)
        assert all(choose(t, y, False) == read(t).legal()[read(t).actions[choose(t, y, False)]%2]
                   for t, y in inferred.items())
    rng = np.random.default_rng(99)
    x = rng.normal(size=(24, 7))
    y = rng.normal(size=24)
    w = rng.normal(size=x.shape[1])
    for tilt in (0., 4.):
        f, g = criterion(w, x, y, tilt, .03)
        eps = 1.e-5
        est = np.array([(criterion(w+d, x, y, tilt, .03)[0] - criterion(w-d, x, y, tilt, .03)[0])/(2*eps)
                        for d in np.eye(len(w))*eps])
        assert np.max(abs(est-g)) < 1.e-8
    h = rng.normal(size=(32,2,6,256))
    for axes in ("odd", "centered"):
        assert np.array_equal(channel(h, axes, FULL), -channel(h[:, ::-1], axes, FULL))
    for pool in POOLS.values():
        for propagated in (True, False):
            order, label, ledger = fitting(pool, propagated)
            print(pool, propagated, len(ledger), len(label), checksum(ledger), flush=True)


if __name__ == "__main__":
    test_fit()
