"""Separate a change in marginal item accuracy from a change in joint success."""

import argparse
from itertools import product
from statistics import mean

from .engine import RUN, atomic, checksum, identity
from .make import load
from .measure import inference
from .record import public, read as parse
from .search import SEEDS
from .seal import commit, finished, read

HERE = RUN / "coupling"
KEYS = ("accuracy", "switch", "coincidence", "action_loss", "joint", "closing_loss", "full")


def factors(ok, operation, closed):
    assert len(ok) == 4 and 0 <= closed <= operation <= min(ok)
    a, b, c, d = ok
    change = (int(a == c) + int(b == d)) / 2
    agreement = int(a * c == b * d)
    # Source-level contributions to the decomposition. Costs carry negative signs.
    row = [sum(ok) / 4, -(1-change)/2, -(1-agreement)/2,
           operation - a*b*c*d, operation, closed - operation, closed]
    assert sum(row[:4]) == row[4] and row[4]+row[5] == row[6]
    return dict(zip(KEYS, row, strict=True))


def selftest():
    seen = set()
    for bits in product((0, 1), repeat=4):
        for action, end in product((0, 1), repeat=2):
            if end > action or action > min(bits):
                continue
            x = factors(bits, action, end)
            seen.add((bits, action, end))
            assert x["accuracy"] >= x["joint"] >= x["full"]
            assert x["switch"] <= 0 and x["coincidence"] <= 0
    assert len(seen) == 18
    return len(seen)


def describe():
    return dict(program=identity(__file__), methods=["paired", "hidden"], seeds=list(SEEDS),
                rows=list(KEYS), exhaustive=selftest())


def score(rows, d):
    assert len(rows) == len(d["decisions"]) == 4*len(d["groups"])
    data = []
    for k, group in enumerate(d["groups"]):
        sl = slice(4*k, 4*k+4)
        ok = []
        for row, choice in zip(rows[sl], d["decisions"][sl], strict=True):
            assert row["source"] == group["source"]
            assert 0 <= choice < 6 and choice in parse(public(row)).legal()
            ok.append(int(row["truth"] % 2 == row["ids"][choice] % 2))
        f = factors(ok, group["joint"], group["full"])
        assert f["action_loss"] == 0 and f["accuracy"] == group["hit"]
        data.append(f)
    return data


def analyze(b, part):
    if part == "test":
        assert finished(b)
    rows = load(part)
    root = RUN / "analysis" / part / str(b)
    m_ids = [r["source"] for r in rows[::4]]
    assert len(set(m_ids)) == len(m_ids)
    results = {}
    arrays = {}
    for tag in ("paired", "hidden"):
        x = [score(rows, read(root/f"{tag}-{s}.json")) for s in SEEDS]
        by_src = [{k: mean(item[k] for item in src) for k in KEYS} for src in zip(*x, strict=True)]
        arrays[tag] = by_src
        results[tag] = dict(
            means={k: mean(z[k] for z in by_src) for k in KEYS},
            seeds=[{k: mean(z[k] for z in v) for k in KEYS} for v in x],
        )
    delta = {k: inference([a[k]-z[k] for a,z in zip(arrays["paired"],arrays["hidden"],strict=True)]) for k in KEYS}
    primary = read(root/"primary.json")
    for key in ("joint","full"):
        assert abs(delta[key]["delta"]-primary[key]["delta"])<1.e-12
    estimates = [delta[k]["delta"] for k in KEYS]
    assert abs(sum(estimates[:4])-estimates[4])<1.e-12
    detail = []
    for l,h in zip(results["paired"]["seeds"],results["hidden"]["seeds"],strict=True):
        step = {k:l[k]-h[k] for k in KEYS}
        assert abs(sum(step[k] for k in KEYS[:4])-step["joint"]) < 1.e-12
        detail.append(step)
    results.update(contrasts=delta, trial_differences=detail)
    (commit if part=="test" else atomic)(HERE/part/f"{b}.json", results)
    print(part, b, *KEYS)
    for label, v in zip([*SEEDS, "avg"], detail+[{k:delta[k]["delta"] for k in KEYS}],strict=True):
        print(label, *(round(v[k]*100,2) for k in KEYS))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part", choices=("design","dev","test"))
    opts=parser.parse_args()
    if opts.part=="design":
        if not (HERE/"plan.json").exists():
            assert not (RUN/"analysis"/"test").exists()
        commit(HERE/"plan.json",describe())
        print(checksum(describe()))
    else:
        assert read(HERE/"plan.json")==describe()
        for b in (4,8):
            analyze(b,opts.part)

