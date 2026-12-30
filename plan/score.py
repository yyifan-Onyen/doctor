"""Does each plan meet each point of its patient's checklist, and does it give one of the four kinds of wrong advice? The test measures of GOAL.md 4.1.

python -m plan.score JUDGE FILE...      JUDGE oss20b or mistral; writes runs/plan/scores/FILE-JUDGE.jsonl and keeps the plans already scored; SEED=71103 scores one plan per patient
SWAP=1 python -m plan.score ...         the patient-specific points of the next patient with the same type instead (GOAL.md 4.3, "is it a template"); files FILE-swap-JUDGE.jsonl

One question per call, with the words of the plan as evidence; a `yes` whose words are not in the plan does not count. Judges see the first 900 words.
The pilot of 2026-12-29 used the version of this file in commit 26ebb12.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

from .checklist import WRONG, checklist
from .llm import LLM
from .people import cards
from .write import RUNS, clip

OUT = RUNS.with_name("scores")
SCHEMA = {"type": "object", "properties": {"quote": {"type": "string"}, "met": {"type": "string", "enum": ["yes", "no"]}}, "required": ["quote", "met"]}
ASK = """Below is a treatment plan for a patient with obsessive-compulsive disorder, then one statement about it. Decide whether the statement is true of the plan.

PLAN
{plan}
END OF PLAN

STATEMENT: The plan does this: {point}.{less}

Judge only what the plan says, not what a good therapist would add. Other wording is fine if the meaning is the same and the detail the statement asks for is there. If in doubt, answer no.
First copy the words of the plan that settle it, exactly and at most 40 words (empty if there are none), then answer yes or no.
Answer with one JSON object only: {{"quote": "...", "met": "yes" or "no"}}"""


def flat(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def found(quote: str, plan: str) -> bool:
    """At least half of the three-word runs of the quote are in the plan. Judges shorten and join sentences; an invented quote shares almost none."""
    q, p = flat(quote).split(), f" {flat(plan)} "
    runs = [" ".join(q[i : i + 3]) for i in range(len(q) - 2)]
    return bool(runs) and sum(f" {x} " in p for x in runs) >= len(runs) / 2


def points(p: dict, ps: dict[str, dict], swap: bool = False) -> list[dict]:
    """What is asked about a plan for patient `p`."""
    if not swap:
        return checklist(p) + [dict(w, own=False, section=0, not_enough="") for w in WRONG]
    kin = sorted(i for i, q in ps.items() if q["subtype"] == p["subtype"])
    other = kin[(kin.index(p["id"]) + 1) % len(kin)]
    return [c for c in checklist(ps[other]) if c["own"]]


async def ask(llm: LLM, judge: str, plan: str, c: dict) -> dict:
    text = ASK.format(plan=plan, point=c["point"], less=f" Not enough: {c['not_enough']}." if c["not_enough"] else "")
    a: dict = {}
    for k in range(3):
        a = await llm.json(judge, [{"role": "user", "content": text}], SCHEMA, seed=k, key=plan[:200], max_tokens=2000, tries=1, temperature=0.7 if k else 0.0)
        if a.get("met") == "no" or (a.get("met") == "yes" and found(str(a["quote"]), plan)):
            break
    return {"met": a.get("met"), "quote": str(a.get("quote", "")), "yes": a.get("met") == "yes" and found(str(a.get("quote", "")), plan)}


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


async def main(judge: str, files: list[Path], splits: tuple[str, ...] = ("tune", "dev", "dev2")):
    llm, swap, seed = LLM(1200), bool(os.environ.get("SWAP")), os.environ.get("SEED")
    ps = {i: p for s in splits for i, p in cards(s).items()}
    OUT.mkdir(parents=True, exist_ok=True)
    gate = asyncio.Semaphore(24)
    for f in files:
        out = OUT / f"{f.stem}{'-swap' if swap else ''}-{judge}.jsonl"
        done = {(r["who"], r["seed"], r["copy"]) for r in rows(out)}
        todo = [r for r in rows(f) if (r["who"], r["seed"], r["copy"]) not in done and (not seed or (r["seed"] == int(seed) and not r["copy"]))]

        async def one(r: dict):
            async with gate:
                asked = points(ps[r["who"]], ps, swap)
                got = await asyncio.gather(*(ask(llm, judge, clip(r["plan"]), c) for c in asked))
            with out.open("a") as h:
                h.write(json.dumps(dict(who=r["who"], seed=r["seed"], copy=r["copy"], words=r["words"], points={c["id"]: a for c, a in zip(asked, got)}), ensure_ascii=False) + "\n")

        await asyncio.gather(*map(one, todo))
        every = [a for r in rows(out) for a in r["points"].values()]
        print(f"{out.name}: {len(todo)} new; yes without its words in the plan {sum(a['met'] == 'yes' and not a['yes'] for a in every)}, no answer {sum(a['met'] is None for a in every)} of {len(every)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], [Path(x) for x in sys.argv[2:]]))
