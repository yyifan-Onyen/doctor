"""Fixed-policy diagnostic of uncertainty about what an account implies.

A statement about which item was revisited sets the move. Read the purpose
evidence and match the actual menu unchanged. The two possible moves are
materialized using the recorded task instances only in this evaluator.
"""

import argparse
from collections import Counter
from itertools import product

from . import seal
from .engine import RUN, checksum, identity
from .make import RESULTS, load
from .reading_bound import reach
from .record import grade
from .search import SEEDS, SIZES

ROOT = RUN / "uncertain-interpretation"
POLICIES = ("paired", "hidden")
FLIPS = tuple(product((0, 1), repeat=2))


def registry():
    return dict(
        input=identity(RESULTS/"manifest.json"), seeds=list(SEEDS), models=list(SIZES),
        code={k: identity("revisit/"+k+".py") for k in ("reading_bound", "reading_audit", "record", "measure")},
        methods=list(POLICIES), quantity="initial action correct on all four",
        aligned="reverse both wordings together", separate="reverse either, enforcing contrast within each wording",
        deletion="exclude a complete source for both methods across seeds",
        budgets=[0, 1, 5, 10, 25, 100],
        stage="development diagnostic, fixed before either test seal",
    )


def bind():
    doc = seal.read(ROOT / "study.json")
    assert doc == registry()
    return checksum(doc)


def decisions(data, folder, name, trial):
    doc = seal.read(folder / f"{name}-{trial}.json")
    actions = doc["decisions"]
    assert len(actions) == len(data) == 4*len(doc["groups"])
    output = []
    for i, grp in enumerate(doc["groups"]):
        block = data[4*i:4*i+4]
        assert all(r["source"] == grp["source"] for r in block)
        assert [r["world"] for r in block] == [0, 0, 1, 1]
        assert [r["variant"] for r in block] == [0, 1, 0, 1]
        assert len({tuple(r["ids"]) for r in block}) == 1
        assert [r["truth"] % 2 for r in block] == [0, 0, 1, 1]
        ans = actions[4*i:4*i+4]
        matrix = [[grade(r, ans[j])["hit"], grade(block[j ^ 2], ans[j])["hit"]] for j, r in enumerate(block)]
        correct = [int(all(z[flip[j % 2]] for j, z in enumerate(matrix))) for flip in FLIPS]
        assert correct[0] == grp["joint"] and sum(correct) <= 1
        output.append(correct)
    return output


def summarize(size, split):
    data = load(split)
    folder = RUN / "analysis" / split / str(size)
    main = seal.read(folder / "primary.json")["joint"]
    sets = {k: [decisions(data, folder, k, t) for t in SEEDS] for k in POLICIES}
    n = len(data)//4
    assert n == len({r["source"] for r in data}) == main["n"]
    raw = [[sum(a[i][j]-b[i][j] for a, b in zip(sets["paired"], sets["hidden"], strict=True))
            for j in range(len(FLIPS))] for i in range(n)]
    output = {}
    for code in ("aligned", "separate"):
        values = [r[::3] if code == "aligned" else r for r in raw]
        rows = [(r[0], min(r), max(r)) for r in values]
        bounds = reach(rows, len(SEEDS))
        assert abs(bounds["value"]-main["delta"]) < 1.e-14
        assert all(abs(a-b) < 1.e-14 for a, b in zip(bounds["envelope"][0], [main["delta"]]*2, strict=True))
        output[code] = bounds
        print(size, split, code, n, "flip/drop/confirm", bounds["first_erasure"], bounds["first_exclusion"],
              bounds["minimum_confirmed"], "worst at 5%", round(100*bounds["envelope"][n//20][0], 3))
    assert all(x[0] >= y[0] and x[1] <= y[1]
               for x, y in zip(output["aligned"]["envelope"], output["separate"]["envelope"], strict=True))
    assert output["aligned"]["deletion"] == output["separate"]["deletion"]
    hist = Counter(tuple(z) for z in raw)
    return dict(results=output, histogram=[[list(k), v] for k, v in sorted(hist.items())],
                original=identity(folder / "primary.json"), score=checksum(sets))


def run(part):
    stamp = bind()
    if part == "test":
        assert all(seal.finished(b) for b in SIZES)
    result = {str(b): summarize(b, part) for b in SIZES}
    seal.commit(ROOT / f"{part}.json", dict(plan=stamp, results=result))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("dev", "test", "register", "check"))
    a = ap.parse_args()
    if a.step == "register":
        seal.commit(ROOT / "study.json", registry())
    if a.step in ("test", "dev"):
        run(a.step)
    else:
        print(bind())
