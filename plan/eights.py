"""Does a reward pick the better plan out of eight? Training compares the eight plans of one patient, so a reward is of use if its best plan needs fewer changes than its worst.

python -m plan.eights score GROUP SIGNAL:JUDGE...   SIGNAL is passages (needed first), items (every matter on its own, eight plans side by side), links (Break-or-Feed), rubric or a; items takes "NAME@EFFORT"
python -m plan.eights known SIGNAL:JUDGE[+SIGNAL:JUDGE...]...   on the development group: is the order of plans 0 and 1 the one of the blind readers?
GROUP is dev (60 patients of the odd pairs-whole-rollout, plans 0 and 1 are the pair) or new (60 other patients). Several signals joined by "+" are added, each measured in its own standard deviation.
Outputs: $R/runs/plan/eights/GROUP-SIGNAL-JUDGE.jsonl, one line per patient with eight scores.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import defaultdict
from statistics import mean, pstdev

from . import rubric
from .judge import asking, judge as by_links, passages
from .links import VALUE
from .llm import LLM
from .pairs import DATA, DEV, OUT as PAIRS, against, interval
from .people import cards, texts
from .signals import by_items, signal_a, table
from .write import clip

OUT = PAIRS.with_name("eights")


def plans(group: str) -> dict[str, list[str]]:
    got = defaultdict(dict)
    for r in map(json.loads, (DEV / f"eights-{group}.jsonl").open()):
        got[r["who"]][r["copy"]] = clip(r["plan"])
    return {w: [p[k] for k in range(8)] for w, p in got.items()}


def stored(name: str) -> dict[str, dict]:
    f = OUT / f"{name}.jsonl"
    return {r["who"]: r for r in map(json.loads, f.open())} if f.exists() else {}


async def score(group: str, names: list[str]):
    llm, gate, eight, card, case = LLM(900), asyncio.Semaphore(24), plans(group), cards("train"), texts("train")
    OUT.mkdir(parents=True, exist_ok=True)
    rubrics = rubric.rubrics("train")

    async def matters(who) -> list[dict[str, str]] | None:
        """What each plan says about each matter, found by the 20B once for all judges."""
        old = stored(f"{group}-passages").get(who)
        if old:
            return old["said"]
        rows = table(card[who])
        got = await asyncio.gather(*(passages(asking(llm, "oss20b", p), p, rows) for p in eight[who]))
        if None in got:
            return None
        with (OUT / f"{group}-passages.jsonl").open("a") as h:
            h.write(json.dumps(dict(who=who, said=got), ensure_ascii=False) + "\n")
        return got

    async def one(name, who):
        signal, _, judge = name.partition(":")
        async with gate:
            if signal == "passages":
                return await matters(who)
            if signal == "items":
                said, (model, _, effort) = await matters(who), judge.partition("@")
                g = said and await by_items(llm, model, said, table(card[who]), effort=effort or "low")
                got = g and dict(scores=[mean([mean([x[i] for x in v]) for v in g.values()]) for i in range(8)], grades=g)
            else:
                ask = {
                    "links": lambda p: by_links(llm, judge, p, card[who]),
                    "a": lambda p: signal_a(llm, judge, p, card[who], case[who]),
                    "rubric": lambda p: rubric.score(llm, p, rubrics[who]),
                }[signal]
                xs = await asyncio.gather(*map(ask, eight[who]))
                value = {"links": lambda x: mean([VALUE[a["effect"]] for a in x.values()]), "a": lambda x: x["score"], "rubric": lambda x: x[0]}[signal]
                got = None if None in xs else dict(scores=[value(x) for x in xs])
        if got:
            with (OUT / f"{group}-{signal}-{judge}.jsonl").open("a") as h:
                h.write(json.dumps(dict(who=who, **got), ensure_ascii=False) + "\n")

    for n in names:
        done, t = stored(f"{group}-{n.replace(':', '-')}"), time.time()
        await asyncio.gather(*(one(n, w) for w in eight if w not in done and (not n.startswith("rubric") or w in rubrics)))
        print(n, len(stored(f"{group}-{n.replace(':', '-')}")), "of", len(eight), f"patients in {time.time() - t:.0f} s", flush=True)


def joined(group: str, name: str) -> dict[str, list[float]]:
    parts = [{w: r["scores"] for w, r in stored(f"{group}-{n.replace(':', '-')}").items()} for n in name.split("+")]
    sd = [mean([pstdev(v) for v in p.values()]) for p in parts]  # within a patient: only the order of the eight matters
    return {w: [sum(p[w][i] / s for p, s in zip(parts, sd)) for i in range(8)] for w in parts[0] if all(w in p for p in parts)}


def known(names: list[str]):
    rows = [r for r in map(json.loads, (DATA / "pairs-whole-rollout.jsonl").open()) if int(r["no"][1:]) % 2]
    for n in names:
        s = joined("dev", n)
        d = {r["no"]: s[r["who"]][r["a"]["copy"]] - s[r["who"]][r["b"]["copy"]] for r in rows if r["who"] in s}
        out = []
        for what, v in against([r for r in rows if r["no"] in d], d).items():
            low, high = interval({str(i): [x] for i, x in enumerate(v)})
            out.append(f"{what} {mean(v):.0%} [{low:.0%}, {high:.0%}] of {len(v)}")
        print(f"  {n:44}", "  ".join(out))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "score":
        asyncio.run(score(rest[0], rest[1:]))
    else:
        known(rest)
