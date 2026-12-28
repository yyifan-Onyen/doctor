"""A public pairing interface for fitting and verification at low label budgets.

Rows can be shuffled. The fit and verification interfaces issue only a
single scalar grade per request. After fitting, a separate retrospective
audit checks all propagated signs and the original acceptance decisions.
"""
import random
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import block_design, public_links
from .engine import checksum
from .infer import key
from .record import public, read
from .search import Outcomes, audit, eligible

PAY = (16, 32, 64, 128, 192)
POOL = max(PAY)
PAIRS = ("random", "volume", "uncertain")
ARMS = ("single", "reversal", "propagate", "regrade")
ORDINARY = ("turn", "shuffle")
MAIN = "volume-propagate"


@dataclass(frozen=True)
class Relation:
    items: tuple
    # One representative and the other wording, followed by their opposites.
    square: tuple
    lookup: dict
    # Each record has two public legal decisions, in opening order.
    legal: tuple


def expose(block):
    t = tuple(map(public, block.rows))
    clusters = public_links.cluster(t[::-1])
    idx = {x: i for i, x in enumerate(t)}
    assert len(t) == len(clusters) == len(idx)
    ids = sorted({v.source[0] for v in clusters.values()}, key=public_links.name)
    square = []
    table = {}
    for a in ids:
        group = clusters[a]
        r = group.restatement
        members = tuple(idx[u] for u in (a, r, group.opposite, clusters[r].opposite))
        assert set(members) == {idx[x] for x in group.source}
        square.append(members)
        for j in members:
            table[j] = (idx[clusters[t[j]].restatement], idx[clusters[t[j]].opposite])
    legal = tuple(read(a).legal() for a in t)
    assert len(square) * 4 == len(table) == len(t)
    assert all(len(z) == 2 and z == v.legal for z, v in zip(legal, block.obs, strict=True))
    return Relation(t, tuple(square), table, legal)


def anchor_rows(links, obs, seed, gram):
    rng = random.Random(key("public-pairs", seed))
    ordinary = [g for g in links.square if obs[g[0]].numeric is None]
    assert len(ordinary) == 240 and all(obs[i].numeric is None for g in ordinary for i in g)
    # Common public pool. Select the four-way anchor before acquiring responses.
    ids = [rng.choice(g) for g in rng.sample(ordinary, POOL)]
    unit = [[j, links.lookup[j][0]] for j in ids]
    rank, gains = block_design.select(gram, unit, POOL)
    uncertainty = sorted(ids, key=lambda j: abs(sum(obs[j].signals)))
    # Do not mark inputs by group for turn-wise acquisition.
    rows = [z for g in unit for j in g for z in (j, links.lookup[j][1])]
    turn_inputs = sorted(rows, key=lambda j: public_links.name(links.items[j]))
    rng.shuffle(turn_inputs)
    independent, merits = block_design.select(gram, [[j] for j in turn_inputs], POOL)
    return dict(random=ids, volume=[ids[i] for i in rank], uncertain=uncertainty,
                turn=[turn_inputs[i] for i in independent], shuffle=turn_inputs[:POOL]), \
        dict(volume=gains, turn=merits)


@lru_cache(None)
def grader(phase):
    assert phase in ("fit", "screen", "confirm")
    return public_links.interface(phase)[1]


def call(links, turn_id, action, phase, queue):
    t = links.items[turn_id]
    hit = grader(phase)(t, action)
    assert hit in (0, 1)
    queue.append((public_links.name(t), action, hit))
    planned = links.legal[turn_id].index(action)
    return planned ^ (1-hit)


def acquire(links, obs, ids, arm):
    """Keep the same paid inputs for single, reversal and propagation."""
    assert arm in ARMS
    chosen, targets, queue = [], [], []
    for j in ids:
        item = call(links, j, obs[j].anchor(), "fit", queue)
        acquired = [(j, item)]
        r, o = links.lookup[j]
        if arm == "reversal":
            acquired.append((o, 1-item))
        if arm == "propagate":
            acquired.append((r, item))
        if arm == "regrade":
            acquired.append((r, call(links, r, obs[r].anchor(), "fit", queue)))
        for z, target in acquired:
            chosen.append(z)
            targets.append(1 if links.legal[z][target] == obs[z].select(0) else -1)
    assert len(chosen) == len(set(chosen))
    assert len(queue) == len(ids)*(2 if arm == "regrade" else 1)
    return np.array(chosen), np.array(targets), queue


def verify(links, before, after, part):
    """Exactly recover the original gate with one query per changed source.

    Observations shared by the two policies do not contribute to a net,
    a regression, a new fix or a change in unsupported assertions. On a
    whole unchanged source, assign equal placeholder records to both.
    """
    assert part in ("screen", "confirm")
    queue = []
    old, new = Outcomes([], []), Outcomes([], [])
    for square in links.square:
        if all(before[j] == after[j] for j in square):
            for out in (old, new):
                out.hit.extend([0]*4)
                out.harm.extend([0]*4)
            continue
        root = square[0]
        item = call(links, root, before[root], part, queue)
        for k, j in enumerate(square):
            correct = item ^ int(k >= 2)
            truth = links.legal[j][correct]
            for decisions, out in ((before, old), (after, new)):
                loc = links.legal[j].index(decisions[j])
                out.hit.append(int(decisions[j] == truth))
                out.harm.append(int(loc != correct and read(links.items[j]).status[loc] != 0))
    result = eligible(old, new) if part == "screen" else audit(old, new)
    return result, dict(n=len(queue), tape=checksum(queue), scope=part, decision=checksum(after))


def controls():
    """Independent checks with full retrospective grading, outside the learner."""
    from . import local_vote as lv
    from .search import SIZES
    rng = random.Random(917)
    for b in SIZES:
        data = lv.Cases.init(b, "fit")
        links = expose(data.block)
        v = lv.Features.build(data, data).kernel("constant")
        obs = data.block.obs
        a, _ = anchor_rows(links, obs, 27, v)
        for stage in PAIRS:
            idx = a[stage]
            x, y, paid = acquire(links, obs, idx, "single")
            dup, d, first = acquire(links, obs, idx, "reversal")
            both, q, second = acquire(links, obs, idx, "propagate")
            full, raw, twice = acquire(links, obs, idx, "regrade")
            assert paid == first == second == twice[::2]
            assert np.array_equal(both, full) and np.array_equal(q, raw)
            assert np.array_equal(dup[::2], x) and np.array_equal(d[::2], y)
            assert np.max(np.abs(d[1::2, None]*v[dup[1::2]] - y[:, None]*v[x])) < 1e-9
        for part in ("screen", "confirm"):
            held = lv.Cases.init(b, part)
            links = expose(held.block)
            before = held.reference()
            old = held.paid(before, "blind", [])
            for prob in (0, .01, .25, 1):
                a = [v[1-v.index(u)] if rng.random() < prob else u
                     for u, v in zip(before, links.legal, strict=True)]
                result, bill = verify(links, before, a, part)
                test = held.paid(a, "blind", [])
                expected = eligible(old, test) if part == "screen" else audit(old, test)
                assert result == expected and bill["n"] <= len(before)//4
                if prob == 0:
                    assert bill["n"] == 0
        print("Propagated signs, rank checks, signed duplicates and both gates passed", b)


if __name__ == "__main__":
    controls()
