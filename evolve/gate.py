"""Is harness B better than harness A? Paired on the same patient, first sessions and luck.

python -m evolve.gate [--judge mistral24b] A.jsonl B.jsonl ...      compares every file with the first; where evolve.rate has been run, also by the rating of the talk
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ALPHA = 0.05  # one-sided
MARGIN = {"relief_turns": 0.5, "repeated": 0.05}  # guards: the mean may not rise by more than this


def signflip(groups: dict[str, list[float]], n: int = 20000) -> float:
    """One-sided p: patients are the units, the sign of each patient's mean difference is flipped at random."""
    m = [sum(v) / len(v) for v in groups.values()]
    if not any(m):
        return 1.0
    r, seen = random.Random(0), sum(m)
    return (1 + sum(sum(x * r.choice((-1, 1)) for x in m) >= seen - 1e-12 for _ in range(n))) / (n + 1)


def compare(a: list[dict], b: list[dict], field: str = "effective") -> dict:
    """`field` is what decides: whether the exposure was effective, or the rating of the talk (`ctrs`)."""
    key = lambda d: (d["start"], d["luck"])
    A, B = {key(d): d for d in a}, {key(d): d for d in b}
    both = sorted(A.keys() & B.keys())
    by = defaultdict(list)
    for k in both:
        by[A[k]["persona"]].append(B[k][field] - A[k][field])
    mean = lambda D, f: sum(float(D[k][f]) for k in both) / len(both)
    out = {
        "n": len(both), "patients": len(by), "a": mean(A, field), "b": mean(B, field),
        "won": sum(B[k][field] > A[k][field] for k in both),
        "lost": sum(B[k][field] < A[k][field] for k in both),
        "p": signflip(by),
        "guards": {f: mean(B, f) - mean(A, f) for f in MARGIN},
        "stages": Counter(B[k]["stage"] for k in both),
    }  # fmt: skip
    out["pass"] = out["p"] < ALPHA and all(out["guards"][f] <= m for f, m in MARGIN.items())
    return out


def load(file: Path, judge: str = "oss") -> list[dict]:
    """Episodes, with `ctrs` where evolve.rate has stored a rating."""
    store = file.with_suffix(".ctrs.json" if judge == "oss" else f".ctrs-{judge}.json")
    given = json.loads(store.read_text()) if store.exists() else {}
    rows = [json.loads(l) for l in file.open()]
    for d in rows:
        if r := given.get(f"{d['start']}|{d['luck']}|{d['seed']}"):
            d["ctrs"] = sum(r.values()) / len(r)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--judge", default="oss", help="whose ratings of the talk are used")
    a = p.parse_args()
    data = [(Path(f).stem, load(Path(f), a.judge)) for f in a.files]
    first = data[0][1]
    for name, rows in data:
        for field in ("effective", "ctrs"):
            if not all(field in d for d in first + rows):
                continue
            r = compare(first, rows, field)
            print(
                f"{name:22} n {r['n']:3} {field:9} {r['a']:.2f} -> {r['b']:.2f}  won {r['won']:2} lost {r['lost']:2}  p {r['p']:.3f}  {'PASS' if r['pass'] else 'no':4}"
                + (f"  guards { {k: round(v, 2) for k, v in r['guards'].items()} }  {dict(r['stages'])}" if field == "effective" else "")
            )
