"""Tables from the scores of plan/score.py and the readings of plan/effects.py.

python -m plan.report FILE...      FILE the plan files, one per arm; each measure is averaged over a patient's plans first, then over patients
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from .checklist import UNREWARDED, WRONG
from .effects import OUT as EFFECTS
from .effects import kappa
from .score import OUT as SCORES

JUDGES = ("oss20b", "mistral")
WRONGS = [w["id"] for w in WRONG]


def mean(x) -> float:
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def load(folder: Path, stem: str, judge: str) -> list[dict]:
    f = folder / f"{stem}-{judge}.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []


def measures(r: dict) -> dict[str, float]:
    """The numbers of one plan: from its scores or from its reading."""
    if "links" in r:
        e = [a["effect"] for a in r["links"].values()]
        return {"Break": e.count("breaks") / len(e), "Feed": e.count("feeds") / len(e)}
    yes = {i: bool(a["met"]) for i, a in r["points"].items()}
    good = {i: v for i, v in yes.items() if i not in WRONGS}
    return {"Checklist": sum(good.values()), "Wrong": sum(yes[i] for i in WRONGS), "Unrewarded": sum(good[i] for i in UNREWARDED), "Words": r["words"]}


def by_patient(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Mean over the plans of each patient."""
    per = defaultdict(list)
    for r in rows:
        per[r["who"]].append(measures(r))
    return {who: {k: mean(m[k] for m in ms) for k in ms[0]} for who, ms in per.items()}


def paired(a: dict[str, dict], b: dict[str, dict], name: str, times: int = 10000) -> tuple[float, float, float]:
    """Mean difference a - b over the same patients, with its 95% interval from resampling patients."""
    d = [a[w][name] - b[w][name] for w in sorted(a.keys() & b.keys())]
    rng = random.Random(0)
    drawn = sorted(mean(rng.choices(d, k=len(d))) for _ in range(times))
    return mean(d), drawn[int(0.025 * times)], drawn[int(0.975 * times) - 1]


def table(stems: list[str], judge: str):
    print(f"\n===== {judge}")
    for s in stems:
        rows = load(SCORES, s, judge)
        both = {k: mean(p[k] for p in by_patient(x).values()) for x in (rows, load(EFFECTS, s, judge)) if x for k in by_patient(x)[x[0]["who"]]}
        print(f"{s:32} n {len(rows):4}  " + "  ".join(f"{k} {v:.0%}" if k in ("Break", "Feed") else f"{k} {v:.2f}" for k, v in both.items()))
    ids = list(load(SCORES, stems[0], judge)[0]["points"]) if load(SCORES, stems[0], judge) else []
    for i in ids:
        print(f"  {i:14}" + "".join(f"{mean(r['points'][i]['met'] for r in load(SCORES, s, judge)):8.2f}" for s in stems) + ("   not rewarded" if i in UNREWARDED else ""))


def agreement(stems: list[str]):
    pairs = defaultdict(list)
    for s in stems:
        a, b = ({(r["who"], r["seed"], r["copy"]): r["points"] for r in load(SCORES, s, j)} for j in JUDGES)
        for k in a.keys() & b.keys():
            for i in a[k]:
                pairs[i].append((bool(a[k][i]["met"]), bool(b[k][i]["met"])))
    if pairs:
        good = [p for i, v in pairs.items() if i not in WRONGS for p in v]
        bad = [p for i in WRONGS for p in pairs[i]]
        print(f"\njudges on the checklist: same {mean(x == y for x, y in good):.0%}, kappa {kappa(good):.2f}; on wrong advice: same {mean(x == y for x, y in bad):.0%}, kappa {kappa(bad):.2f}")
        print("  kappa per point: " + ", ".join(f"{i} {kappa(v):.2f}" for i, v in pairs.items()))


if __name__ == "__main__":
    names = [Path(x).stem for x in sys.argv[1:]]
    for j in JUDGES:
        table(names, j)
    agreement(names)
