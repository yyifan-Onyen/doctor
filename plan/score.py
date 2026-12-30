"""Does each plan meet each point of its patient's checklist, and does it give one of the four kinds of wrong advice? The test measures of GOAL.md 4.1.

python -m plan.score JUDGE FILE...      JUDGE oss20b or mistral; writes runs/plan/scores/FILE-JUDGE.jsonl and keeps the plans already scored; SEED=71103 scores one plan per patient
SWAP=1 python -m plan.score ...         the patient-specific points of the next patient with the same type instead (GOAL.md 4.3, "is it a template"); files FILE-swap-JUDGE.jsonl

One call per point. A point is split into one to three plain statements that must all be true, each with the words of the plan as evidence; a `yes` whose words are not in the plan does not count. Exposure tasks are listed by the judge and counted by the program. Judges see the first 900 words.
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
TASKS = 5  # exposure tasks that a plan needs for the point `tasks`
YES_NO = {"type": "object", "properties": {"quote": {"type": "string"}, "true": {"type": "string", "enum": ["yes", "no"]}}, "required": ["quote", "true"]}
ASK = """Below is a treatment plan for a patient with obsessive-compulsive disorder.

PLAN
{plan}
END OF PLAN

Decide for each statement whether it is true of this plan. "It" is the plan.
{facts}

Judge only what the plan says, not what a good therapist would add. The plan may use other words, but the detail that the statement asks for must be there. What the plan forbids, it does not recommend.
For each statement first copy the words of the plan that settle it, exactly and at most 30 words (empty if there are none), then answer yes or no.
Answer with one JSON object only: {form}"""
LIST = """Below is a treatment plan for a patient with obsessive-compulsive disorder who fears this: "{fear}"

PLAN
{plan}
END OF PLAN

List the different exposure tasks of the plan. A task counts only if
- the patient does something in it that sets off this fear, in reality or in imagination;
- it is concrete enough to be done tomorrow: it says exactly what to do, and where or for how long.
The same task with another duration or on another day is the same task. Leave out headings, goals, rules for the compulsions, homework logs and vague tasks such as "face harder situations".
For each task copy the words of the plan that describe it, exactly and at most 25 words.
Answer with one JSON object only: {{"tasks": ["...", "..."]}}"""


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
        return [dict(c, fear=p["card"]["core_fear"]) for c in checklist(p)] + [dict(w, own=False, section=0, facts=[w["fact"]]) for w in WRONG]
    kin = sorted(i for i, q in ps.items() if q["subtype"] == p["subtype"])
    other = kin[(kin.index(p["id"]) + 1) % len(kin)]
    return [dict(c, fear=ps[other]["card"]["core_fear"]) for c in checklist(ps[other]) if c["own"]]


async def ask(llm: LLM, judge: str, plan: str, c: dict) -> dict:
    """Is the point met, and the words it rests on. `met` is None if the judge gives no readable answer."""
    call = lambda text, schema, k: llm.json(judge, [{"role": "user", "content": text}], schema, seed=k, key=plan[:200], max_tokens=2500, tries=1, temperature=0.7 if k else 0.0)
    a: dict = {}
    if c["id"] == "tasks":
        for k in range(3):
            a = await call(LIST.format(plan=plan, fear=c["fear"]), {"type": "object", "properties": {"tasks": {"type": "array", "items": {"type": "string"}}}, "required": ["tasks"]}, k)
            if isinstance(a.get("tasks"), list):
                real = [x for x in dict.fromkeys(map(str, a["tasks"])) if found(x, plan)]
                return {"met": len(real) >= TASKS, "quote": " | ".join(real)}
        return {"met": None, "quote": ""}
    names = [str(i) for i in range(1, len(c["facts"]) + 1)]
    schema = {"type": "object", "properties": dict.fromkeys(names, YES_NO), "required": names}
    text = ASK.format(plan=plan, facts="\n".join(f"{i}. {x}." for i, x in zip(names, c["facts"])), form="{" + ", ".join(f'"{i}": {{"quote": "...", "true": "yes" or "no"}}' for i in names) + "}")
    for k in range(3):
        a = await call(text, schema, k)
        if all(isinstance(a.get(i), dict) and a[i].get("true") in ("yes", "no") for i in names):
            if all(a[i]["true"] == "no" or found(str(a[i].get("quote")), plan) for i in names):
                break
        else:
            a = {}
    if not a:
        return {"met": None, "quote": ""}
    return {"met": all(a[i]["true"] == "yes" and found(str(a[i].get("quote")), plan) for i in names), "quote": " | ".join(f"{a[i]['true']}: {a[i].get('quote', '')}" for i in names)}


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
        print(f"{out.name}: {len(todo)} new; no answer {sum(a['met'] is None for a in every)} of {len(every)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], [Path(x) for x in sys.argv[2:]]))
