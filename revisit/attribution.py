"""An exhaustive partition of the gap between a single reply and a completed interview."""

import argparse
from collections import Counter
from itertools import product
from statistics import mean

from .engine import RUN, atomic, checksum, identity
from .make import load
from .rankings import standard
from .seal import commit, finished, read

HERE = RUN / "failure-sources"
STAGES = ("invalid", "neither", "one", "reversed", "mixed", "operation", "summary", "complete")
DISPLAY = (
    "base", "grpo", "sft", "ppo", "target-grpo", "target-sft", "fused-grpo", "fused-sft",
    "hidden", "paired", "canonical", "key_numbers"
)


def partition(bits, action, end):
    """Each bit says that the selected item is right at that position."""
    assert len(bits) == 4 and int(end) <= int(action) <= min(int(x == 1) for x in bits)
    if any(b < 0 for b in bits):
        return "invalid"
    responsive = (bits[0] == bits[2]) + (bits[1] == bits[3])
    if responsive < 2:
        return ["neither", "one"][responsive]
    if not any(bits):
        return "reversed"
    if not all(bits):
        return "mixed"
    if not action:
        return "operation"
    return "complete" if end else "summary"


def exhaustive():
    names = Counter()
    for bits in product((-1, 0, 1), repeat=4):
        for end, action in product(range(2), repeat=2):
            if end > action or (action and set(bits) != {1}):
                continue
            point = partition(bits, action, end)
            names[point] += 1
            truth = (0, 0, 1, 1)
            guess = [k ^ (1-b) for k, b in zip(truth, bits, strict=True)]
            if -1 not in bits:
                flip = sum(guess[j] != guess[j+2] for j in (0, 1))
                wins = sum(bits[j] + bits[j+2] == 2 for j in (0, 1))
                assert sum(bits) == 2*wins + 2-flip
                assert flip == {"neither": 0, "one": 1}.get(point, 2)
    assert names == dict(invalid=65, neither=4, one=8, reversed=1, mixed=2, operation=1,
                         summary=1, complete=1), names
    return names


def classify(rows, results):
    assert len(rows) == 4 * len(results["groups"]) == len(results["decisions"])
    fields = Counter()
    shifts, both, state, hits = [], [], [], []
    trace = []
    for i, status in enumerate(results["groups"]):
        s = slice(4*i, 4*i+4)
        target = [x["truth"] for x in rows[s]]
        assert target[0] == target[1] and target[2] == target[3] and target[0] % 2 != target[2] % 2
        selected = [x["ids"][a] if 0 <= a < 6 else -1
                    for x, a in zip(rows[s], results["decisions"][s], strict=True)]
        assert status["source"] == rows[4*i]["source"]
        success = [int(y % 2 == z % 2) if z >= 0 else -1 for y, z in zip(target, selected, strict=True)]
        assert status["joint"] == int(target == selected)
        assert status["object_joint"] == int(set(success) == {1})
        point = partition(success, target == selected, status["full"])
        fields[point] += 1
        trace.append(point)
        if point == "invalid":
            continue
        for j in (0, 1):
            a, b = selected[j], selected[j+2]
            shifts.append(int(a % 2 != b % 2))
            both.append(int(success[j] == success[j+2] == 1))
            state.append(int(a == b))
            hits.extend([success[j], success[j+2]])
    assert sum(hits) == 2*sum(both)+len(shifts)-sum(shifts)
    n = len(trace)
    assert n == sum(fields.values())
    m = results["means"]
    assert abs((fields["complete"] + fields["summary"])/n - m["joint"]) < 1.e-12
    assert abs(fields["complete"]/n - m["full"]) < 1.e-12
    rates = {k: fields[k]/n for k in STAGES}
    if shifts:
        rates.update(flip=mean(shifts), directed=mean(both), identical=mean(state), item=mean(hits))
    rates.update(action=m["joint"], full=m["full"], reply=m["hit"], object_joint=m["object_joint"])
    return dict(rates=rates, events=trace)


def plan():
    return dict(code=identity(__file__), stages=list(STAGES), methods=[m for m,_ in standard(4, "test")],
                exhaustive=dict(exhaustive()), order=["W0-A", "W0-B", "W1-A", "W1-B"])


def run(b, part):
    assert read(HERE/"plan.json") == plan()
    if part == "test":
        assert finished(b)
    rows = load(part)
    stats = {}
    print(b, part, *STAGES, 'item acc, pair flip, visible action unchanged, joint')
    for title, fs in standard(b, part):
        if part == "dev" and not all(f.is_file() for f in fs):
            continue
        models = [classify(rows, read(f)) for f in fs]
        keys = set.intersection(*(set(d["rates"]) for d in models))
        rates = {k: mean(d["rates"][k] for d in models) for k in sorted(keys)}
        assert abs(sum(rates[k] for k in STAGES) - 1.) < 1.e-11
        stats[title] = dict(models=models, rates=rates)
        if title in DISPLAY:
            print(title, *(round(rates[k]*100, 2) for k in (*STAGES, "item", "flip", "identical", "action")))
    path = HERE / part / f"{b}.json"
    (atomic if part == "dev" else commit)(path, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("design", "dev", "test"))
    p.add_argument("sizes", nargs="*", type=int)
    a = p.parse_args()
    if a.part == "design":
        if not (HERE/"plan.json").exists():
            assert not (RUN/"analysis"/"test").exists()
        commit(HERE/"plan.json", plan())
        print(checksum(plan()), exhaustive())
    else:
        for b in a.sizes or (4, 8):
            run(b, a.part)

