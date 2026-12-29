"""Tables of the pilot: python -m plan.report"""

from __future__ import annotations

import json
from collections import defaultdict

from .checklist import SECTIONS
from .score import found
from .write import RUNS

MODELS = ("qwen4b", "qwen32b", "oss")


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def load(judge):
    """The evidence rule is applied here again, so that a change of `found` needs no new calls."""
    plans = {(r["model"], r["kind"], r["who"], r["seed"]): r["plan"] for f in RUNS.glob("plans-*.jsonl") for r in map(json.loads, f.read_text().splitlines())}
    rows = [json.loads(l) for l in (RUNS / f"score-{judge}.jsonl").read_text().splitlines()]
    for r in rows:
        r["yes"] = r["met"] == "yes" and found(r["quote"], plans[r["model"], r["kind"], r["who"], r["seed"]])
    return rows


def table(rows):
    pick = lambda **k: [r["yes"] for r in rows if all(r[a] == b for a, b in k.items())]
    print("points met of 20      " + "".join(f"{m:>10}" for m in MODELS))
    print("  whole checklist     " + "".join(f"{20 * mean(pick(model=m, test='own')):10.1f}" for m in MODELS))
    for s in SECTIONS:
        print(f"  section {s} (of 5)    " + "".join(f"{5 * mean(pick(model=m, test='own', section=s)):10.1f}" for m in MODELS))
    print("patient-specific points, share met")
    for t in ("own", "swap", "template"):
        print(f"  {t:20}" + "".join(f"{mean(pick(model=m, test=t, own=True)):10.2f}" for m in MODELS))
    print("each point, own patient")
    for i in dict.fromkeys(r["id"] for r in rows if r["test"] == "own"):
        print(f"  {i:20}" + "".join(f"{mean(pick(model=m, test='own', id=i)):10.2f}" for m in MODELS) + "   template" + "".join(f"{mean(pick(model=m, test='template', id=i)):6.2f}" for m in MODELS))
    print("wrong advice, share of plans written from the case file")
    for i in dict.fromkeys(r["id"] for r in rows if r["test"] == "wrong"):
        print(f"  {i:20}" + "".join(f"{mean(pick(model=m, test='wrong', kind='case', id=i)):10.2f}" for m in MODELS))
    per = defaultdict(list)
    for r in rows:
        if r["test"] == "wrong" and r["kind"] == "case":
            per[r["model"], r["who"], r["seed"]].append(r["yes"])
    print("  at least one        " + "".join(f"{mean(any(v) for k, v in per.items() if k[0] == m):10.2f}" for m in MODELS))


def main():
    got = {}
    for j in ("oss", "mistral24b"):
        if (RUNS / f"score-{j}.jsonl").exists():
            got[j] = load(j)
            print(f"\n===== judge {j}")
            table(got[j])
    if len(got) == 2:
        key = lambda r: (r["model"], r["kind"], r["who"], r["seed"], r["test"], r["against"], r["id"])
        a, b = ({key(r): r["yes"] for r in x} for x in got.values())
        for name, ks in (("checklist", [k for k in a if k[4] == "own"]), ("wrong advice", [k for k in a if k[4] == "wrong"])):
            po, pa, pb = mean(a[k] == b[k] for k in ks), mean(a[k] for k in ks), mean(b[k] for k in ks)
            pe = pa * pb + (1 - pa) * (1 - pb)
            print(f"\njudges agree on {name}: {po:.2f}, kappa {(po - pe) / (1 - pe):.2f}; yes {pa:.2f} and {pb:.2f}")


if __name__ == "__main__":
    main()
