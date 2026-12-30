"""What would a reward teach? Among the plans one model wrote for one patient, which one does each reward prefer? No training needed.

python -m plan.prefer read SPLIT FILE...     gpt-oss-20b reads the generic items on the plans three times; writes runs/plan/prefer/FILE.jsonl
                                             SPLIT-manual: items whose writer knew the treatment manual; writes runs/plan/prefer/with-manual/FILE.jsonl
python -m plan.prefer show FILE...           compares both rewards (gpt-oss-20b) with what Mistral finds: the links (plan/effects.py) and, with other questions, the checklist and the wrong advice (plan/score.py)

GRPO only uses differences between plans for the same patient, so every number here is taken within one patient and one plan file.
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from .effects import OUT as EFFECTS
from .links import reward
from .llm import LLM
from .report import load, mean, measures
from .rubric import rubrics, score
from .score import OUT as SCORES
from .write import RUNS, clip

OUT = RUNS.with_name("prefer")
READINGS = 3
GAP = {"Feed": 2, "Break": 2, "Wrong": 1, "Checklist": 3}  # plans count as different from this many links, points or kinds of advice on
FEWER = ("Feed", "Wrong")


def key(r: dict) -> tuple:
    return r["who"], r["seed"], r["copy"]


async def read(split: str, files: list[Path]):
    llm, items, gate = LLM(1200), rubrics(split), asyncio.Semaphore(24)
    folder = OUT / "with-manual" if split.endswith("-manual") else OUT
    folder.mkdir(parents=True, exist_ok=True)
    for f in files:
        out = folder / f.name
        done = {key(r) for r in map(json.loads, out.open())} if out.exists() else set()

        async def one(r: dict):
            async with gate:
                got = [await score(llm, clip(r["plan"]), items[r["who"]], first=10 * k) for k in range(READINGS)]
            if None not in got:
                with out.open("a") as h:
                    h.write(json.dumps(dict(who=r["who"], seed=r["seed"], copy=r["copy"], values=[g[0] for g in got], said=[g[1] for g in got])) + "\n")

        await asyncio.gather(*(one(r) for r in map(json.loads, f.open()) if r["who"] in items and key(r) not in done))
        print(f.stem, len(done), "there before", flush=True)


def table(stems: list[str]) -> list[list[dict]]:
    """One group per patient and file: for each plan the readings of both rewards and what Mistral finds."""
    groups = defaultdict(list)
    for s in stems:
        ours, links, points = ({key(r): r for r in load(d, s, j)} for d, j in ((EFFECTS, "oss20b"), (EFFECTS, "mistral"), (SCORES, "mistral")))
        extra = OUT / "with-manual" / f"{s}.jsonl"
        informed = {key(r): r["values"] for r in map(json.loads, extra.open())} if extra.exists() else {}
        for r in map(json.loads, (OUT / f"{s}.jsonl").open()):
            k = key(r)
            if informed and k not in informed:
                continue
            if k in ours and k in links and k in points:
                votes = [[a["votes"][i] for a in ours[k]["links"].values() if i < len(a["votes"])] for i in range(READINGS)]
                if not all(votes):  # a reading that failed as a whole
                    continue
                n = len(links[k]["links"])
                groups[s, r["who"]].append({
                    "Rubric reward": r["values"],
                    **({"Rubric + Manual": informed[k]} if informed else {}),
                    "Break-or-Feed": [reward(v) for v in votes],
                    "found": {m: x * (n if m in ("Break", "Feed") else 1) for m, x in {**measures(links[k]), **measures(points[k])}.items()},
                })
    return [dict(who=w, plans=p) for (_, w), p in groups.items()]


def corr(pairs: list[tuple[float, float]]) -> float:
    """Correlation of pairs that are already centred within their group."""
    a, b, ab = sum(x * x for x, _ in pairs), sum(y * y for _, y in pairs), sum(x * y for x, y in pairs)
    return ab / (a * b) ** 0.5 if a * b else float("nan")


def centred(groups: list[dict], f, g) -> list[tuple[float, float]]:
    out = []
    for x in groups:
        a, b = [f(p) for p in x["plans"]], [g(p) for p in x["plans"]]
        out += [(u - mean(a), v - mean(b)) for u, v in zip(a, b)]
    return out


def right(groups: list[dict], f, name: str) -> tuple[int, int]:
    """Pairs of plans that Mistral finds clearly different, and in how many the reward is higher for the better one; ties count half."""
    won = n = 0
    for x in groups:
        for i, a in enumerate(x["plans"]):
            for b in x["plans"][:i]:
                d = a["found"][name] - b["found"][name]
                if abs(d) >= GAP[name] - 1e-9:
                    better, worse = (a, b) if (d > 0) != (name in FEWER) else (b, a)
                    won += 1 if f(better) > f(worse) else 0.5 if f(better) == f(worse) else 0
                    n += 1
    return won, n


def interval(groups: list[dict], f, times: int = 2000) -> tuple[float, float]:
    """95% interval from drawing patients again."""
    per = defaultdict(list)
    for x in groups:
        per[x["who"]].append(x)
    rng, who = random.Random(0), sorted(per)
    drawn = sorted(f([x for w in rng.choices(who, k=len(who)) for x in per[w]]) for _ in range(times))
    return drawn[int(0.025 * times)], drawn[int(0.975 * times) - 1]


def share(groups: list[dict], f, name: str) -> tuple[float, float, float, int]:
    """How often the reward `f` gives the better plan the higher score, with its interval, and the number of pairs."""
    won, n = right(groups, f, name)
    part = lambda g: (lambda w, k: w / k if k else 0.5)(*right(g, f, name))
    return won / n, *interval(groups, part), n


def show(stems: list[str]):
    groups = table(stems)
    print(f"{len({x['who'] for x in groups})} patients, {sum(len(x['plans']) for x in groups)} plans, in groups of the same patient and file")
    for name in [x for x in groups[0]["plans"][0] if x != "found"]:
        once, three = (lambda p: p[name][0]), (lambda p: mean(p[name]))
        same = mean(corr(centred(groups, lambda p, i=i: p[name][i], lambda p, j=j: p[name][j])) for i, j in ((0, 1), (0, 2), (1, 2)))
        print(f"\n{name}: two readings of the same plans correlate {same:.2f}; with the number of words {corr(centred(groups, once, lambda p: p['found']['Words'])):+.2f}")
        for m in GAP:
            for how, f in (("one reading", once), ("three readings", three)):
                got, low, high, n = share(groups, f, m)
                print(f"  {m:10} {how:15} prefers the better plan in {got:.0%} [{low:.2f}, {high:.2f}] of {n} pairs; r {corr(centred(groups, f, lambda p, m=m: p['found'][m])):+.2f}")


def against(stems: list[str], ours: str = "Break-or-Feed", times: int = 1000):
    """The difference between our reward and the others on the same pairs, one reading, with intervals from drawing patients again."""
    per = defaultdict(list)
    for x in table(stems):
        per[x["who"]].append(x)
    rng, who = random.Random(0), sorted(per)
    draws = [[x for w in rng.choices(who, k=len(who)) for x in per[w]] for _ in range(times)]
    part = lambda groups, name, m: (lambda w, n: w / n)(*right(groups, lambda p: p[name][0], m))
    every = [x for v in per.values() for x in v]
    for other in [x for x in every[0]["plans"][0] if x not in ("found", ours)]:
        for m in GAP:
            d = sorted(part(g, ours, m) - part(g, other, m) for g in draws)
            print(f"{ours} - {other}, {m}: {part(every, ours, m) - part(every, other, m):+.0%} [{d[int(0.025 * times)]:+.2f}, {d[int(0.975 * times) - 1]:+.2f}]")


if __name__ == "__main__":
    if sys.argv[1] == "read":
        asyncio.run(read(sys.argv[2], [Path(x) for x in sys.argv[3:]]))
    else:
        show([Path(x).stem for x in sys.argv[2:]])
        against([Path(x).stem for x in sys.argv[2:]])
