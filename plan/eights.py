"""Does a reward pick the better plan out of eight? Training compares the eight plans of one patient, so a reward is of use if its best plan needs fewer changes than its worst.

python -m plan.eights score GROUP SIGNAL:JUDGE...   SIGNAL is passages (needed first), items (every matter on its own, eight plans side by side), links (Break-or-Feed), same-links (its ablation with the same seven matters for all patients), mistakes, rubric or a; items takes "NAME@EFFORT"
python -m plan.eights known SIGNAL:JUDGE[+SIGNAL:JUDGE...]...   on the development group: is the order of plans 0 and 1 the one of the blind readers?
python -m plan.eights test|last|clean SIGNAL:JUDGE[+...]...    does the reader put the best plan of the reward before its worst? On the group new, on last, and on last as read again by readers without any notes of the project (data/plan/eights-readers*.jsonl)
GROUP is dev (60 patients of the odd pairs-whole-rollout, plans 0 and 1 are the pair), new (60 other patients, read on 2026-12-30 and since then used for development) or last (84 others). Joined signals: "corrected" is links minus mistakes; "only breaks" and "only feeds" are the halves of links. Several signals joined by "+" are added, each measured in its own standard deviation.
Outputs: $R/runs/plan/eights/GROUP-SIGNAL-JUDGE.jsonl, one line per patient with eight scores.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import defaultdict
from statistics import correlation, mean, pstdev

from . import rubric
from .judge import asking, passages
from .judge import judge as by_links
from .links import VALUE, same_for_all
from .llm import LLM
from .pairs import DATA, DEV, against, interval
from .pairs import OUT as PAIRS
from .people import cards, texts
from .signals import by_items, mistakes, signal_a, table
from .write import clip

OUT = PAIRS.with_name("eights")
READ = {"new": ("eights-readers.jsonl", "new"), "last": ("eights-readers-last.jsonl", "last"), "clean": ("eights-readers-clean.jsonl", "last")}  # the readers' file and the group of plans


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
        got = await asyncio.gather(*(passages(asking(llm, "oss20b"), p, rows) for p in eight[who]))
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
                    "same-links": lambda p: by_links(llm, judge, p, card[who], rows=same_for_all()),
                    "mistakes": lambda p: mistakes(llm, judge, p, table(card[who])),
                    "a": lambda p: signal_a(llm, judge, p, card[who], case[who]),
                    "rubric": lambda p: rubric.score(llm, p, rubrics[who]),
                }[signal]
                xs = await asyncio.gather(*map(ask, eight[who]))
                links = lambda x: mean([VALUE[a["effect"]] for a in x.values()])
                value = {"links": links, "same-links": links, "mistakes": lambda x: -mean([a["bad"] for a in x.values()]), "a": lambda x: x["score"], "rubric": lambda x: x[0]}[signal]
                got = None if None in xs else dict(scores=[value(x) for x in xs])
                if got and signal.endswith("links"):
                    got["effects"] = [{k: a["effect"] for k, a in x.items()} for x in xs]
        if got:
            with (OUT / f"{group}-{signal}-{judge}.jsonl").open("a") as h:
                h.write(json.dumps(dict(who=who, **got), ensure_ascii=False) + "\n")

    for n in names:
        done, t = stored(f"{group}-{n.replace(':', '-')}"), time.time()
        await asyncio.gather(*(one(n, w) for w in eight if w not in done and (not n.startswith("rubric") or w in rubrics)))
        print(n, len(stored(f"{group}-{n.replace(':', '-')}")), "of", len(eight), f"patients in {time.time() - t:.0f} s", flush=True)


def joined(group: str, name: str) -> dict[str, list[float]]:
    if name == "corrected":  # Break-or-Feed minus the mistakes, on their own scales
        a, b = (stored(f"{group}-{n}-oss20b") for n in ("links", "mistakes"))
        return {w: [x + y for x, y in zip(a[w]["scores"], b[w]["scores"])] for w in a if w in b}
    if name in ("only breaks", "only feeds"):  # the two halves of Break-or-Feed, from a run of links that kept the effects
        half = {"only breaks": {"breaks": 1}, "only feeds": {"feeds": -1}}[name]
        return {w: [mean([half.get(e, 0) for e in x.values()]) for x in r["effects"]] for w, r in stored(f"{group}-links-oss20b-again").items()}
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


def ranks(v: list[float]) -> list[float]:
    return [sum(y < x for y in v) + (sum(y == x for y in v) - 1) / 2 for x in v]


def together(a: list[float], b: list[float]) -> float:
    """Rank correlation of two scores of the eight plans; 0 if one of them makes no difference between the plans."""
    return correlation(ranks(a), ranks(b)) if len(set(a)) > 1 and len(set(b)) > 1 else 0.0


def picked(score: list[float], reader: dict) -> tuple[float, float, float]:
    """The plan with the highest and the one with the lowest score: is the first before the second for the reader, and how many necessary changes does it save? The third number counts dangers saved. Ties count with their mean."""
    best, worst = ([i for i, x in enumerate(score) if x == f(score)] for f in (max, min))
    if len(best) == 8:
        return 0.5, 0.0, 0.0
    two = [(b, w) for b in best for w in worst]
    danger = lambda i: i in reader["danger"]
    return tuple(mean(x) for x in ([reader["order"].index(b) < reader["order"].index(w) for b, w in two], [reader["changes"][w] - reader["changes"][b] for b, w in two], [danger(w) - danger(b) for b, w in two]))


def test(names: list[str], read: str):
    file, group = READ[read]
    rows, eight = [json.loads(l) for l in (DATA / file).open()], plans(group)
    words = {w: [float(len(x.split())) for x in p] for w, p in eight.items()}
    two = [r for r in rows if len(r["readers"]) == 2]
    say = lambda v, f: f"{f.format(mean(v))} [{', '.join(f.format(x) for x in interval({str(i): [x] for i, x in enumerate(v)}))}]"
    if two:
        a = [picked([-r["readers"][1]["order"].index(i) for i in range(8)], r["readers"][0])[0] for r in two]
        c = [together([-r["readers"][0]["order"].index(i) for i in range(8)], [-r["readers"][1]["order"].index(i) for i in range(8)]) for r in two]
        print(f"two readers, {len(two)} patients: best of one before worst of the other {mean(a):.0%}, rank correlation {mean(c):.2f}")
    first = None
    for n in names:
        s = {w: [float(x) for x in v] for w, v in words.items()} if n == "length" else joined(group, n)
        got = {r["who"]: (*picked(s[r["who"]], r["readers"][0]), together(s[r["who"]], [-r["readers"][0]["order"].index(i) for i in range(8)])) for r in rows if r["who"] in s}
        per = {m: [got[r["who"]][0] for r in rows if r["who"] in got and r["model"] == m] for m in ("qwen4b", "qwen8b")}
        long = [together(s[w], words[w]) for w in got]
        print(f"{n}, {len(got)} patients")
        print("  best before worst", say([x[0] for x in got.values()], "{:.0%}"), *(f"{m} {mean(v):.0%} of {len(v)}" for m, v in per.items()))
        print("  necessary changes saved", say([x[1] for x in got.values()], "{:+.2f}"), " dangers saved", f"{mean([x[2] for x in got.values()]):+.2f}")
        print("  rank correlation with the reader", say([x[3] for x in got.values()], "{:+.2f}"), *(f"{m} {mean([got[r['who']][3] for r in rows if r['who'] in got and r['model'] == m]):+.2f}" for m in per), " with length", f"{mean(long):+.2f}")
        if first:
            both = [w for w in first if w in got]
            print("  first signal minus this one: best before worst", say([first[w][0] - got[w][0] for w in both], "{:+.0%}"), " changes saved", say([first[w][1] - got[w][1] for w in both], "{:+.2f}"), " rank correlation", say([first[w][3] - got[w][3] for w in both], "{:+.2f}"))
        first = first or got


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "score":
        asyncio.run(score(rest[0], rest[1:]))
    else:
        known(rest) if what == "known" else test(rest, {"test": "new"}.get(what, what))
