"""Is a judge right about plan fragments whose effect was fixed when they were written?

python -m plan.check_judge JUDGE SET [REASONING]      SET: tune and check (patients 000-007 and 008-023 of data/plan/fragments.txt, both used for wording the questions by now), dev (fragments-dev.txt, 16 other patients: second check, on 2026-12-30 at 06:40), last (fragments-last.txt: third check, read once)

Each fragment is judged on its own, with all links of its patient, and counts for the link it was written for. A kind of link passes at .90 (GOAL.md 4.4). Three votes, as in the tests; the first vote alone shows the judge as it is used in training.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter

from mgate.llm import ROOT, Usage

from .cases import DEV, patients
from .judge import voted
from .links import VALUE, kind
from .llm import LLM
from .write import RUNS

FILE = ROOT / "data/plan/fragments.txt"
ORDER = ["fear", "avoid", "distress", "visible", "covert", "certainty", "family"]  # as in the sections of a plan
NAME = {v: k for k, v in VALUE.items()}


def fragments(part: str) -> dict[str, dict[str, tuple[str, str]]]:
    out: dict = {}
    file, split = {"dev": ("fragments-dev.txt", "dev"), "last": ("fragments-last.txt", "tune")}.get(part, (FILE.name, "tune"))
    for l in FILE.with_name(file).read_text().splitlines():
        if not l.startswith("#"):
            who, link, label, text = l.split(" ", 3)
            if part in ("dev", "last") or (int(who) < 8) == (part == "tune"):
                out.setdefault(f"ocd-course-{split}-{who}", {})[link] = (NAME[int(label)], text)
    return out


def plan(rows: dict[str, tuple[str, str]]) -> str:
    return "\n".join(rows[k][1] for k in sorted(rows, key=lambda k: (ORDER.index(kind(k)), k)))


async def main(name: str, part: str, reasoning: str = "low"):
    llm, ps, use = LLM(), {p["id"]: p for x in DEV for p in patients(x)}, Usage()
    jobs = [(i, link, label, text) for i, r in fragments(part).items() for link, (label, text) in r.items()]
    got = await asyncio.gather(*(voted(llm, name, text, ps[i], reasoning=reasoning, usage=use) for i, _, _, text in jobs))
    rows = [dict(who=i, link=k, label=label, text=text, **(g[k] if g else {"effect": "none", "votes": ["none"], "passage": ""})) for (i, k, label, text), g in zip(jobs, got)]
    path = RUNS.with_name("judge") / f"{part}-{name}-{reasoning}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    for title, said in (("three votes", lambda r: r["effect"]), ("first vote", lambda r: r["votes"][0])):
        n, ok = Counter(kind(r["link"]) for r in rows), Counter(kind(r["link"]) for r in rows if said(r) == r["label"])
        print(f"{name} {part} {reasoning}, {title}: {sum(ok.values()) / len(rows):.3f};", " ".join(f"{k} {ok[k]}/{n[k]}{'' if ok[k] >= 0.9 * n[k] else ' (below .90)'}" for k in n))
        print("  written -> judged:", ", ".join(f"{a}->{b} {m}" for (a, b), m in sorted(Counter((r["label"], said(r)) for r in rows).items())))
    for r in rows:
        if r["effect"] != r["label"]:
            print(f"  {r['who'][-3:]} {r['link']}: {r['label']} -> {' '.join(r['votes'])} | {r['text'][:170]}")


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
