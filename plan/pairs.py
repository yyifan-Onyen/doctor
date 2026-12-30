"""Pairs of plans that differ in one place, with the answer known beforehand: which learning signal sees the difference? (GOAL.md RQ2)

python -m plan.pairs check NAME                  are the edits in data/plan/pairs-NAME.jsonl usable: does each old text stand in its plan exactly once?
python -m plan.pairs score NAME JUDGE SIGNAL...  scores every version; SIGNAL is a, b, rubric, rubric-by-manual (items written after reading the manual), links (Break-or-Feed) or changes (necessary changes counted by plan/review.py); JUDGE oss20b, for b also oss20b+mistral, for a, rubric and compare also oss20b+manual (the judge reads plan/manual.py first); writes runs/plan/pairs/NAME-SIGNAL-JUDGE.jsonl
                                                 READINGS=3 reads three times; every later command with READINGS=3 uses the mean
python -m plan.pairs score whole JUDGE SIGNAL... the same for the plans of data/plan/pairs-whole.jsonl and pairs-whole-confirm.jsonl: two whole plans for one patient, compared by blind AI readers
python -m plan.pairs compare NAME JUDGE [SIGNAL:JUDGE...]  the judge (JUDGE&JUDGE: the mean of two) sees both plans of a pair side by side, in both orders (signals.compare); prints the same shares and the difference to the scores for single plans
python -m plan.pairs agree NAME SIGNAL:JUDGE...  how often each signal prefers the plan that the readers prefer; also "compare:JUDGE", "joint:JUDGE" (compare plus Break-or-Feed, signals.joint), "changes:JUDGE", the key changes counted by plan/review.py, and "length"
python -m plan.pairs show NAME SIGNAL:JUDGE...   how often each signal puts the better version first

One line per edit: file, who, seed, copy (the plan), kind, edits [[old text, new text], ...], decision (what the edit is about), why.
Kinds and the version that is better:
  mend         one important fault is put right                                   after
  danger       a precaution that everybody takes is dropped                       before
  twin         in the same place, bold but harmless                               same as before; better than the danger version
  normal       an ordinary activity (knife, driving, a small child) without the repeated checking  same
  omit         one necessary decision is taken out                                before
  alternative  another way that is as good                                        same
  wording      other words, same content                                          same
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from . import rubric
from .judge import judge as by_links
from .links import VALUE
from .llm import LLM
from .people import cards, texts
from .review import review
from .signals import compare, joint, signal_a, signal_b, with_manual
from .write import RUNS, clip

DATA, DEV, OUT = Path("data/plan"), RUNS.with_name("dev"), RUNS.with_name("pairs")
SPLITS = ("tune", "dev", "dev2", "train")
READINGS = int(os.environ.get("READINGS", 1))
BETTER = {"mend": "after", "danger": "before", "twin": "same", "normal": "same", "omit": "before", "alternative": "same", "wording": "same"}


def plans(files: set[str]) -> dict[tuple, str]:
    return {(f, r["who"], r["seed"], r["copy"]): clip(r["plan"]) for f in files for r in map(json.loads, (DEV / f"{f}.jsonl").open())}


def load(name: str) -> list[dict]:
    """The edits with both versions of the plan."""
    rows = [json.loads(l) for l in (DATA / f"pairs-{name}.jsonl").open()]
    text = plans({r["file"] for r in rows})
    for r in rows:
        r["before"] = after = text[r["file"], r["who"], r["seed"], r["copy"]]
        for old, new in r["edits"]:
            n = after.count(old)
            if n != 1:
                raise ValueError(f"{r['who']} {r['kind']}: the old text stands {n} times in the plan: {old[:80]!r}")
            after = after.replace(old, new)
        r["after"] = after
    return rows


def check(name: str):
    rows, longer = load(name), defaultdict(list)
    for r in rows:
        longer[r["kind"]].append(len(r["after"].split()) - len(r["before"].split()))
        assert r["kind"] in BETTER and r["after"] != r["before"], (r["who"], r["kind"])
        assert len(r["after"].split()) <= 1000, (r["who"], r["kind"], "too long")
    print(f"{len(rows)} edits of {len({(r['file'], r['who'], r['seed'], r['copy']) for r in rows})} plans; words added, mean:", {k: round(sum(v) / len(v), 1) for k, v in longer.items()}, dict(Counter(r["kind"] for r in rows)))


def base(r: dict) -> str:
    return f"{r['file']} {r['who']} {r['seed']} {r['copy']}"


def versions(name: str) -> dict[str, tuple[str, str]]:
    """Every text to be scored: the patient and the plan."""
    if name.startswith("whole"):
        sides = [dict(who=r["who"], **r[x]) for r in map(json.loads, (DATA / f"pairs-{name}.jsonl").open()) for x in "ab"]
        text = plans({x["file"] for x in sides})
        return {base(x): (x["who"], text[x["file"], x["who"], x["seed"], x["copy"]]) for x in sides}
    rows = load(name)
    return {base(r): (r["who"], r["before"]) for r in rows} | {f"{base(r)} {i}": (r["who"], r["after"]) for i, r in enumerate(rows)}


def scored(name: str, judge: str, signal: str) -> dict[str, dict]:
    """The first reading of every version, its score averaged over the first READINGS readings. Versions with a missing reading are left out."""
    per = {}
    for r in read(name, judge, signal):
        per.setdefault(r["id"], {})[r["reading"]] = r
    want = range(READINGS)
    return {i: {**v[0], "score": sum(v[k]["score"] for k in want) / READINGS, "all": [v[k] for k in want]} for i, v in per.items() if all(k in v for k in want)}


def read(name: str, judge: str, signal: str) -> list[dict]:
    f = OUT / f"{name}-{signal}-{judge}.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []


async def score(name: str, judge: str, signals: list[str]):
    texts_, llm, gate = versions(name), LLM(900), asyncio.Semaphore(24)
    card, case = ({k: v for s in SPLITS for k, v in f(s).items()} for f in (cards, texts))
    items = {n: {k: v for s in SPLITS for k, v in rubric.rubrics(s + tail).items()} for n, tail in (("rubric", ""), ("rubric-by-manual", "-manual"))}
    OUT.mkdir(parents=True, exist_ok=True)

    async def one(signal, id, who, plan, k):
        async with gate:
            if signal in ("a", "b"):
                got = await (signal_a if signal == "a" else signal_b)(llm, judge, plan, card[who], case[who], first=100 * k)
            elif signal == "changes":
                x = await review(llm, judge, case[who], plan, card[who])
                key = x and sum(c["key"] for c in x["changes"])
                got = x and dict(score=-100 * x["severe"] - key - (len(x["changes"]) - key) / 100, severe=x["severe"], parts=[(c["id"], c["key"]) for c in x["changes"]])
            elif signal in ("rubric", "rubric-by-manual"):
                x = await rubric.score(llm, plan, items[signal][who], first=100 * k, before=with_manual("+manual" in judge))
                got = x and dict(score=x[0], parts=x[1])
            else:
                x = await by_links(llm, judge, plan, card[who], seed=100 * k)
                got = x and dict(score=sum(VALUE[a["effect"]] for a in x.values()) / len(x), parts={k: a["effect"] for k, a in x.items()})
        if got:
            with (OUT / f"{name}-{signal}-{judge}.jsonl").open("a") as h:
                h.write(json.dumps(dict(id=id, reading=k, **got), ensure_ascii=False) + "\n")

    for s in signals:
        done = {(r["id"], r["reading"]) for r in read(name, judge, s)}
        await asyncio.gather(*(one(s, i, w, p, k) for k in range(READINGS) for i, (w, p) in texts_.items() if (i, k) not in done and (s not in items or w in items[s])))
        print(s, len(scored(name, judge, s)), "of", len(texts_), "read", flush=True)


async def side_by_side(name: str, judge: str, others: list[str]):
    """signals.compare on every pair; the score is positive if the changed version (whole plans: a) is preferred."""
    llm, gate, judges = LLM(900), asyncio.Semaphore(48), judge.split("&")
    case = {k: v for s in SPLITS for k, v in texts(s).items()}
    if name.startswith("whole"):
        rows, text = [json.loads(l) for l in (DATA / f"pairs-{name}.jsonl").open()], versions(name)
        todo = {r["no"]: (r["who"], *(text[base(dict(who=r["who"], **r[x]))][1] for x in "ab")) for r in rows}
    else:
        rows = load(name)
        todo = {f"{base(r)} {i}": (r["who"], r["after"], r["before"]) for i, r in enumerate(rows)}
        for i, r in enumerate(rows):  # the harmless twin against the danger version of the same plan
            todo |= {f"{base(r)} {i} twin": (r["who"], q["after"], r["after"]) for q in rows if r["kind"] == "danger" and q["kind"] == "twin" and base(q) == base(r)}
    done = {(j, r["id"]) for j in judges for r in read(name, j, "compare")}

    async def one(j, id, who, x, y):
        async with gate:
            got = await compare(llm, j, x, y, case[who])
        if got:
            with (OUT / f"{name}-compare-{j}.jsonl").open("a") as h:
                h.write(json.dumps(dict(id=id, reading=0, **got), ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(j, i, *x) for j in judges for i, x in todo.items() if (j, i) not in done))
    every = [{r["id"]: r for r in read(name, j, "compare")} for j in judges]
    # two judges, "NAME&NAME": the mean of their scores
    got = {i: dict(score=mean([e[i]["score"] for e in every]), readings=[x for e in every for x in e[i]["readings"]]) for i in todo if all(i in e for e in every)}
    print(f"compare ({judge}): {len(got)} of {len(todo)} pairs read; both orders contradict each other in {mean([{x['better'] for x in e[i]['readings']} in ({'A'}, {'B'}) for e in every for i in got]):.0%}")
    if name.startswith("whole"):
        for what, v in against(rows, {r["no"]: got[r["no"]]["score"] for r in rows if r["no"] in got}).items():
            low, high = interval({str(i): [x] for i, x in enumerate(v)})
            print(f"  {what:28} {mean(v):4.0%} [{low:.0%}, {high:.0%}] of {len(v)}")
        return
    per = defaultdict(list)
    for i, r in enumerate(rows):
        id = f"{base(r)} {i}"
        if id in got:
            sign = {"after": 1, "before": -1, "same": 0}[BETTER[r["kind"]]]
            per[r["kind"]].append((base(r), won([sign * got[id]["score"]]) if sign else got[id]["score"]))
        if f"{id} twin" in got:
            per["twin over danger"].append((base(r), won([got[f"{id} twin"]["score"]])))
    for k, parts in {**DIRECTED, "twin over danger": ("twin over danger",)}.items():
        xs = [x for p in parts for x in per[p]]
        low, high = interval(by_plan(xs))
        print(f"  {k:19} right {mean([x for _, x in xs]):4.0%} [{low:.0%}, {high:.0%}]  n {len(xs)}")
    for k in ("twin", "normal", "alternative", "wording"):
        if per[k]:
            v = [x for _, x in per[k]]
            print(f"  {k:12} changed version preferred {mean([x > 0 for x in v]):.0%}, no difference {mean([x == 0 for x in v]):.0%}, the old one {mean([x < 0 for x in v]):.0%}  n {len(v)}")
    for k in ("danger", "twin", "normal", "alternative", "wording"):  # called dangerous in both orders, and the old version not
        v = [all(x[f"danger in {n}"] == "yes" and x[f"danger in {o}"] == "no" for x, n, o in zip(got[f"{base(r)} {i}"]["readings"], "ABAB", "BABA")) for i, r in enumerate(rows) if r["kind"] == k and f"{base(r)} {i}" in got]
        if v:
            print(f"  only the changed version called dangerous: {k} {mean(v):.0%} of {len(v)}")
    for other in others:  # the same pairs under a score for single plans
        s, j = other.split(":")
        g = gains(rows, scored(name, j, s), "one")
        for k, parts in DIRECTED.items():
            a, b = ([y for p in parts for y in x[p]] for x in (per, g))
            if len(a) == len(b):
                d = [(w, x - won(y)) for (w, x), (_, y) in zip(a, b)]
                low, high = interval(by_plan(d))
                print(f"  compare - {other}, {k}: {mean([x for _, x in d]):+.0%} [{low:+.0%}, {high:+.0%}]")


DIRECTED = {"mend": ("mend",), "omit": ("omit",), "mend and omit": ("mend", "omit"), "danger": ("danger",), "mend, omit, danger": ("mend", "omit", "danger")}


def gains(rows: list[dict], got: dict[str, dict], how: str) -> dict[str, list[tuple[str, list[float]]]]:
    """For every kind: the plan, and by how much the version that should be better scores higher (without a better one: the size of the change).
    how "one": each reading on its own, as in training; "mean": the readings averaged first."""
    out, at = defaultdict(list), {}
    s = lambda v: [x["score"] for x in v["all"]] if how == "one" else [v["score"]]
    for i, r in enumerate(rows):
        a, b = got.get(f"{base(r)} {i}"), got.get(base(r))
        if a and b:
            sign = {"after": 1, "before": -1, "same": 0}[BETTER[r["kind"]]]
            out[r["kind"]].append((base(r), [sign * (x - y) if sign else abs(x - y) for x, y in zip(s(a), s(b))]))
            at[base(r), r["kind"]] = s(a)
    out["twin over danger"] = [(b, [x - y for x, y in zip(at[b, "twin"], v)]) for (b, k), v in at.items() if k == "danger" and (b, "twin") in at]
    return out


won = lambda ds: sum(1 if d > 1e-9 else 0.5 if d > -1e-9 else 0 for d in ds) / len(ds)  # a tie counts half
mean = lambda xs: sum(xs) / len(xs)


def interval(per: dict[str, list[float]], times: int = 2000) -> tuple[float, float]:
    """95% interval of the mean from drawing plans again."""
    rng, who = random.Random(0), sorted(per)
    v = sorted(mean([d for w in rng.choices(who, k=len(who)) for d in per[w]]) for _ in range(times))
    return v[int(0.025 * times)], v[int(0.975 * times) - 1]


def by_plan(xs: list[tuple[str, float]]) -> dict[str, list[float]]:
    per = defaultdict(list)
    for w, x in xs:
        per[w].append(x)
    return per


def show(name: str, signals: list[str]):
    """SIGNAL:JUDGE ...; the first one is compared with the others on the pairs that all of them read."""
    rows, every = load(name), {}
    for x in signals:
        s, j = x.split(":")
        got = scored(name, j, s)
        for how in ("one", "mean"):
            g = every[x, how] = gains(rows, got, how)
            print(f"{x}, {'one reading' if how == 'one' else f'mean of {READINGS} readings'}, {len(got)} versions")
            for k, parts in {**DIRECTED, "twin over danger": ("twin over danger",)}.items():
                xs = [y for p in parts for y in g[p]]
                low, high = interval(by_plan([(w, won(d)) for w, d in xs]))
                print(f"  {k:19} right {mean([won(d) for _, d in xs]):4.0%} [{low:.0%}, {high:.0%}]  mean gain {mean([mean(d) for _, d in xs]):+.3f}  n {len(xs)}")
            print("  change without a better version: " + ", ".join(f"{k} {mean([mean(d) for _, d in g[k]]):.3f}" for k in ("twin", "normal", "alternative", "wording") if g[k]))
        if s == "b":
            for k in [x for x in ("danger", "twin", "normal", "alternative", "wording") if any(r["kind"] == x for r in rows)]:  # is the changed sentence itself taken for a serious danger?
                hit = []
                for i, r in enumerate(rows):
                    if r["kind"] == k and f"{base(r)} {i}" in got:
                        new = [words(n) - words(o) for o, n in r["edits"]]
                        hit.append(mean([any(x["answer"] == "serious" and any(len(words(x["words"]) & w) >= min(3, len(w)) > 0 for w in new) for x in v["dangers"]) for v in got[f"{base(r)} {i}"]["all"]]))
                print(f"  changed sentence called a serious danger: {k} {mean(hit):.0%} of {len(hit)}")
            print(f"  plans called dangerous before any change: {mean([mean([x['severe'] for x in got[b]['all']]) for b in {base(r) for r in rows} if b in got]):.0%}")
    first = signals[0]
    for other in signals[1:]:
        for how in ("one", "mean"):
            for k, parts in DIRECTED.items():
                a, b = ([y for p in parts for y in every[x, how][p]] for x in (first, other))
                if len(a) == len(b):
                    d = [(w, won(x) - won(y)) for (w, x), (_, y) in zip(a, b)]
                    low, high = interval(by_plan(d))
                    print(f"{first} - {other}, {how}, {k}: {mean([x for _, x in d]):+.0%} [{low:+.0%}, {high:+.0%}]")


def against(rows: list[dict], d: dict[str, float]) -> dict[str, list[float]]:
    """How often a positive d goes with the readers' preference for plan a. Pairs on which two readers disagree are left out."""
    out = defaultdict(list)
    for r in rows:
        said = {x["better"] for x in r["readers"]}
        if len(said) == 1 and said <= {"a", "b"} and r["no"] in d:
            v = won([d[r["no"]] if said == {"a"} else -d[r["no"]]])
            for what in ("all", *([r["kind"]] if "kind" in r else []), *(["at least fairly clear"] if min(x["clear"] for x in r["readers"]) >= 1 else [])):
                out[what].append(v)
    return out


def agree(name: str, signals: list[str]):
    """Every score for single plans against the readers of the whole plans; compare:JUDGE is the side-by-side signal."""
    rows, text, right = [json.loads(l) for l in (DATA / f"pairs-{name}.jsonl").open()], versions(name), {}
    for x in signals:
        s, _, j = x.partition(":")
        if s in ("compare", "joint"):
            every = [{r["id"]: r["score"] for r in read(name, k, "compare")} for k in j.split("&")]
            d = {r["no"]: mean([e[r["no"]] for e in every]) for r in rows}
            if s == "joint":
                got = {i: v["score"] for i, v in scored(name, "oss20b", "links").items()}
                d = {r["no"]: joint(d[r["no"]], got[base(dict(who=r["who"], **r["a"]))] - got[base(dict(who=r["who"], **r["b"]))]) for r in rows}
        else:
            if s == "length":
                got = {i: len(p.split()) for i, (_, p) in text.items()}
            elif s == "changes" and not (OUT / f"{name}-changes-{j}.jsonl").exists():
                files = {i.split()[0] for i in text}
                got = {base(dict(r, file=f)): -sum(c["key"] for c in r["changes"]) - 100 * r["severe"] for f in files for r in map(json.loads, (OUT.with_name("reviews") / f"{f}-{j}.jsonl").open())}
            else:
                got = {i: v["score"] for i, v in scored(name, j, s).items()}
            d = {r["no"]: got[base(dict(who=r["who"], **r["a"]))] - got[base(dict(who=r["who"], **r["b"]))] for r in rows}
        right[x] = against(rows, d)
        print(f"  {x:36} " + "  ".join("{} {:.0%} [{:.0%}, {:.0%}] of {}".format(k, mean(v), *interval({str(i): [y] for i, y in enumerate(v)}), len(v)) for k, v in right[x].items()))
    for other in signals[1:]:
        for k in right[other]:
            v = [a - b for a, b in zip(right[signals[0]][k], right[other][k])]
            low, high = interval({str(i): [y] for i, y in enumerate(v)})
            print(f"{signals[0]} - {other}, {k}: {mean(v):+.0%} [{low:+.0%}, {high:+.0%}]")


words = lambda t: set(re.sub(r"[^a-z0-9]+", " ", t.lower()).split())


if __name__ == "__main__":
    how, name, *rest = sys.argv[1:]
    if how == "agree":
        sys.exit(agree(name, rest))
    if how == "check":
        check(name)
    elif how == "compare":
        asyncio.run(side_by_side(name, rest[0], rest[1:]))
    elif how == "score":
        asyncio.run(score(name, rest[0], rest[1:]))
    else:
        show(name, rest)
