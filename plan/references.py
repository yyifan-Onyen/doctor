"""Plans by gpt-oss-20b with the manual in its prompt: what SFT imitates, and the reference answers from which the rubrics of the Rubric reward are written.

python -m plan.references SPLIT COPIES [EFFORT]   SPLIT tune, dev, dev2 or train; writes runs/plan/references/SPLIT.jsonl and keeps the plans already there; EFFORT medium or high instead of low: a trial of a stronger teacher, written to SPLIT-EFFORT.jsonl

A plan is kept if it has the four sections in order and at most 900 words, the rule every policy is asked to follow. Nothing else is selected.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys

from .checklist import SECTIONS
from .llm import LLM
from .people import texts
from .write import RUNS, WORDS, prompt

OUT = RUNS.with_name("references")
SHORT = "\n\nWrite about 600 words. Use the four section titles exactly as given, each on its own line, with sentences and short bullet lists under them. No tables, no other headings."  # without this gpt-oss-20b wrote tables and 1,050 to 1,700 words


def usable(plan: str) -> str | None:
    """The plan with its four titles written as the task asks; None if a section is missing, out of order or cut off, or the plan is too long."""
    plan, end = re.sub(r"[\u202f\u00a0]", " ", plan), 0
    for i, s in SECTIONS.items():
        title = re.compile(rf"^\W*(?:{i}\W+)?{re.escape(s).replace(chr(92) + '-', '[-‑–]')}\W*$", re.M | re.I)
        if not (m := title.search(plan, end)):
            return None
        head = plan[: m.start()].rstrip()
        start = f"{head}\n\n{i}. {s}\n" if head else f"{i}. {s}\n"
        plan, end = start + plan[m.end() :].lstrip(), len(start)
    return plan if len(plan.split()) <= WORDS and not re.search(r"\b(\w+)( \1\b){3}", plan) else None


def references(split: str) -> list[dict]:
    f = OUT / f"{split}.jsonl"
    return [json.loads(l) for l in f.open()] if f.exists() else []


async def main(split: str, copies: int, effort: str = "low"):
    name = split if effort == "low" else f"{split}-{effort}"
    llm, cases, f, gate = LLM(1200), texts(split), OUT / f"{name}.jsonl", asyncio.Semaphore(100)
    f.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["who"], r["copy"]) for r in references(name)}
    tries = []

    async def one(who: str, copy: int):
        async with gate:
            for k in range(12):
                r = await llm.clients["oss20b"].chat.completions.create(model="oss20b", messages=[{"role": "user", "content": prompt(cases[who], "manual") + SHORT}], temperature=0.8, seed=100 * copy + k, max_tokens=4000 if effort == "low" else 12000, reasoning_effort=effort)
                plan = usable((r.choices[0].message.content or "").strip())
                if plan and r.choices[0].finish_reason == "stop":
                    tries.append(k + 1)
                    with f.open("a") as h:
                        h.write(json.dumps(dict(who=who, copy=copy, words=len(plan.split()), plan=plan), ensure_ascii=False) + "\n")
                    return
            print("no usable plan for", who, copy)

    await asyncio.gather(*(one(w, c) for c in range(copies) for w in cases if (w, c) not in done))
    n = sorted(r["words"] for r in references(name))
    print(f"{name}: {len(tries)} new, {sum(tries)} written for them, {len(n)} in all, words median {n[len(n) // 2]}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:]))
