"""Independent downstream ranking audit from the locked evaluation archive.

Run directly with the original analysis ZIP, this file, close_bounds.py
and NumPy. Archive code is never extracted, imported or executed.
"""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from . import close_bounds as solver
else:
    import close_bounds as solver

ORIGINAL = "62abf5d5dfcb0b7f35d6beb9a41fcb425291142ebb1880e1c370b7082f786aeb"
SIZES = (4, 8)
LETTERS = "ABCDEF"
ARMS = ("paired", "hidden")
FIELDS = ("kind", "level", "status")


def load(archive):
    assert __debug__
    assert sha256(Path(archive).read_bytes()).hexdigest() == ORIGINAL
    with ZipFile(archive) as z:
        def entry(stem):
            return json.loads(gzip.decompress(z.read(f"LastQuestion/data/{stem}.json.gz")))
        rows = entry("episodes-test")
        answers = {b: entry(f"columns-{b}-test")["end"] for b in SIZES}
        readers = {b: entry(f"report-{b}")["trials"] for b in SIZES}
        return rows, answers, readers


def analyze(rows, answers, readers):
    n = len(rows)//4
    assert 4*n == len(rows) == 4096 and len(answers) == 8*n
    strata = []
    replies = []
    need = np.zeros((n,4), dtype=bool)
    bad = np.zeros_like(need)
    gold = []
    for t, row in enumerate(rows):
        i, j = divmod(t,4)
        assert i == row["source"] and j == 2*row["world"]+row["variant"]
        key = tuple(row[f] for f in FIELDS)
        if not j:
            strata.append(key)
        assert key == strata[-1]
        goal = row["truth"]
        assert sorted(row["ids"]) == list(range(6))
        gold.append(LETTERS[row["ids"].index(goal)])
        if goal >= 2:
            continue
        need[i,j] = True
        # The final prompt includes the full dialogue and the displayed menu.
        # Distinct dialogues already suffice to distinguish these inputs.
        replies.append((row["opening"],row["response"],tuple(row["options"])))
        final = row["ids"][LETTERS.index(answers[2*t+goal])]
        bad[i,j] = final != goal+4
    assert len(set(replies)) == len(replies) == 2048
    m, actual = need.sum(1), bad.sum(1)
    assert Counter(m.tolist()) == {0:256, 2:512, 4:256}
    assert np.all(~bad | need)
    joint = {}
    complete = {}
    for a in ARMS:
        assert len(readers[a]) == 3
        bits = []
        for run in readers[a]:
            correct = np.array([x == y for x, y in zip(run["letters"],gold,strict=True)]).reshape(n,4)
            hits = correct.all(1)
            assert "".join(map(str,hits.astype(int).tolist())) == run["joint"]
            passed = (correct & ~bad).all(1)
            assert np.array_equal(passed, hits & (actual == 0))
            for label, data in (("joint",hits),("full",passed),("hit",correct)):
                assert abs(run["means"][label]-data.mean()) < 1.e-12
            bits.append(hits)
        joint[a] = np.asarray(bits,dtype=int)
        complete[a] = joint[a]*(actual==0)[None,:]
    first = joint[ARMS[0]]-joint[ARMS[1]]
    last = complete[ARMS[0]]-complete[ARMS[1]]
    d = first.sum(0)
    scale = int(first.size)
    assert np.array_equal(first*(actual==0),last)
    lo, hi, avg = solver.frontier(d,m)
    thresholds = solver.thresholds(d,m,lo,hi)
    seed_bounds = []
    k = int(bad.sum())
    for j, one in enumerate(first):
        low, high, _ = solver.frontier(one,m)
        seed_bounds.append(dict(first=int(one.sum()),last=int(last[j].sum()),
                                low=int(low.value[k]),high=int(high.value[k]),
                                **solver.thresholds(one,m,low,high)))
    points = [0,k,int(m.sum())]
    for name in ("tie_or_worse","reverse"):
        if thresholds[name] is not None:
            points.append(thresholds[name])
    points = sorted(set(points))
    masks = []
    for which in (lo,hi):
        witnesses = {}
        for count in points:
            allocation = which.witness(count)
            test = need & (np.cumsum(need,axis=1) <= allocation[:,None])
            assert int(test.sum()) == count and (test <= need).all()
            assert (first*(~test.any(1))).sum() == which.value[count]
            witnesses[str(count)] = np.flatnonzero(test.ravel()).tolist()
        masks.append(witnesses)

    # The same error allocation, across all methods AND across all seeds.
    extreme = []
    clean = []
    validity = []
    for side in (-1,1):
        result = solver.matched(d,m,actual,strata,side)
        extreme.append(result["score"])
        clean.append(result["shuffled"])
        donor = np.asarray(result["donors"])
        assert all(strata[j] == strata[t] for j,t in enumerate(donor))
        # An error vector indexes warranted prompts in local display order,
        # even when another member of the stratum asks in a different world.
        any_failed = np.array([bad[t,need[t]].any() for t in donor])
        assert result["shuffled"] == int((first*(~any_failed)).sum())
        validity.append(result)
    observed = int(last.sum())
    low, high = int(lo.value[k]), int(hi.value[k])
    assert low <= extreme[0] <= clean[0] <= observed <= clean[1] <= extreme[1] <= high
    return dict(n=n,denominator=scale,questions=int(m.sum()),errors=k,
                lost=int((actual>0).sum()),status_counts=np.bincount(actual).tolist(),
                initial=int(d.sum()),observed=observed,zero_cost=int(d[m==0].sum()),
                extrema=[low,high],random_mean=float(avg[k]),stratified=extreme,permuted=clean,
                cells=len(set(strata)),cell_sizes=sorted(set(Counter(strata).values())),
                early=thresholds,individual=seed_bounds,
                support={str(int(v)):int((d[m>0]==v).sum()) for v in range(-3,4)},
                low=lo.value.tolist(),high=hi.value.tolist(),uniform=avg.tolist(),
                input=dict(d=d.tolist(),needed=m.tolist(),missed=actual.tolist()),
                witnesses=masks,conditional=validity)


def summarize(out):
    print("size   first  joint+last   misses  raw bounds  random  within cells  permuted  threshold")
    for b in SIZES:
        x = out["models"][str(b)]
        def fmt(v):
            return f"{100*v/x['denominator']:+.2f}"
        def pair(name):
            return "["+",".join(map(fmt,x[name]))+"]"
        print(b,fmt(x["initial"]),fmt(x["observed"]),x["errors"],pair("extrema"),
              fmt(x["random_mean"]),pair("stratified"),pair("permuted"),x["early"],
              "lost",x["lost"],"cells",x["cells"],x["cell_sizes"])
        print(b,[(t['first'],t['last'],t['low'],t['high'],t['reverse']) for t in x["individual"]])


def results(path):
    rows, posts, systems = load(path)
    return dict(original=ORIGINAL,models={str(b):analyze(rows,posts[b],systems[b]) for b in SIZES})


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--expect")
    options = parser.parse_args()
    stats = results(options.archive)
    summarize(stats)
    stamp = fingerprint(stats)
    if options.expect:
        assert options.expect == stamp
    print(stamp)

