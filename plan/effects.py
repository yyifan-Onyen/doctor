"""What each plan does to the links of its patient, read by one judge, and how far two judges agree.

python -m plan.effects JUDGE FILE...     (SEED=71104 in front: only the first plan of each patient with that seed) writes runs/plan/effects/FILE-JUDGE.jsonl; plans already judged are kept
python -m plan.effects agree FILE...     agreement of oss20b and mistral on the same plans
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from mgate.llm import Usage

from .cases import DEV, patients
from .judge import voted
from .links import VALUE, kind, reward
from .llm import LLM
from .write import RUNS, clip

OUT = RUNS.with_name("effects")
JUDGES = ("oss20b", "mistral")
key = lambda r: (r["who"], r["seed"], r.get("copy", 0))


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def kappa(pairs: list[tuple[str, str]]) -> float:
    n, a, b = len(pairs), Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    same, chance = sum(x == y for x, y in pairs) / n, sum(a[k] * b[k] for k in a) / n**2
    return (same - chance) / (1 - chance) if chance < 1 else 1.0


async def read(name: str, files: list[Path]):
    llm, ps, use, t0 = LLM(1200), {p["id"]: p for x in DEV for p in patients(x)}, Usage(), time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(24)
    for f in files:
        out = OUT / f"{f.stem}-{name}.jsonl"
        done = {key(r) for r in rows(out)}
        todo = [r for r in rows(f) if r["who"] in ps and key(r) not in done and (not os.environ.get("SEED") or (r["seed"] == int(os.environ["SEED"]) and not r.get("copy")))]

        async def one(r):
            async with gate:  # otherwise the last requests of a long list wait for longer than the client allows
                got = await voted(llm, name, clip(r["plan"]), ps[r["who"]], usage=use)
            if got:
                with out.open("a") as h:
                    h.write(json.dumps(dict(who=r["who"], seed=r["seed"], copy=r.get("copy", 0), reward=reward([a["effect"] for a in got.values()]), links=got), ensure_ascii=False) + "\n")

        await asyncio.gather(*map(one, todo))
        s = time.time() - t0
        print(f"{out.name}: {len(todo)} new of {len(rows(f))}, {s:.0f}s, {use.completion / s:.0f} tokens per second out, {use.completion / max(len(todo), 1):.0f} per plan")


def agree(files: list[Path]):
    pairs, lines = {}, []
    for f in files:
        a, b = ({key(r): r for r in rows(OUT / f"{f.stem}-{j}.jsonl")} for j in JUDGES)
        both = sorted(a.keys() & b.keys())
        for k in both:
            for link, x in a[k]["links"].items():
                y = b[k]["links"][link]
                pairs.setdefault(kind(link), []).append((x["effect"], y["effect"]))
                lines.append((f.stem, k, link, x, y))
        for j, d in zip(JUDGES, (a, b)):
            e = Counter(v["effect"] for k in both for v in d[k]["links"].values())
            print(f"{f.stem} {j}: {len(both)} plans, " + ", ".join(f"{k} {e[k] / sum(e.values()):.0%}" for k in VALUE) + f", mean reward {sum(d[k]['reward'] for k in both) / len(both):+.2f}")
    every = [p for v in pairs.values() for p in v]
    print(f"all links: same {sum(x == y for x, y in every) / len(every):.0%}, kappa {kappa(every):.2f}")
    for k, v in pairs.items():
        print(f"  {k}: n {len(v)}, same {sum(x == y for x, y in v) / len(v):.0%}, kappa {kappa(v):.2f};", ", ".join(f"{x[:1]}/{y[:1]} {c}" for (x, y), c in Counter(v).most_common()))
    return lines


if __name__ == "__main__":
    files = [Path(x) for x in sys.argv[2:]]
    agree(files) if sys.argv[1] == "agree" else asyncio.run(read(sys.argv[1], files))
