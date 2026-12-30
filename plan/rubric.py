"""The Rubric reward (GOAL.md 4.1), after Rubrics as Rewards (Gunjal et al., 2025, arXiv 2507.17746): gpt-oss-20b writes scoring items for each case file, and a plan is worth the weighted share of the items it meets.

python -m plan.rubric SPLIT [manual]      writes runs/plan/rubrics/SPLIT.jsonl from the case files and the reference plans of plan/references.py
                                          manual: the writer also gets the treatment manual (SPLIT-manual.jsonl); only for the comparison in plan/prefer.py, no baseline of GOAL.md

As in the paper: 7 to 20 items, conditioned on the question and a reference answer; four categories with the weights of its explicit version (section 4.4); every item judged on its own, yes or no; reward = sum of the weights met / sum of all weights.
The paper's prompt words pitfalls as faults, its footnote 3 as faults avoided. Here they are worded as faults and count as met when the plan does not commit them, which is what the formula needs.
The paper's other version, one rating from 1 to 10 for all items together, scored slightly higher there. We keep the explicit one, so that the two rewards differ only in where the items come from.
"""

from __future__ import annotations

import asyncio
import json
import re
import sys

from mgate.llm import example, parse_json

from .llm import LLM
from .manual import MANUAL
from .people import texts
from .references import references
from .write import RUNS, TASK

OUT = RUNS.with_name("rubrics")
WEIGHT = {"Essential": 1.0, "Important": 0.7, "Optional": 0.3, "Pitfall": 0.9}
ITEM = {"type": "object", "properties": {"category": {"type": "string", "enum": list(WEIGHT)}, "title": {"type": "string"}, "description": {"type": "string"}}}
FORM = {"type": "object", "properties": {"items": {"type": "array", "items": ITEM}}}
WRITE = """You are an expert rubric writer. Write the evaluation criteria ("rubric") by which the quality of an answer to the task below will be judged. The criteria must be specific to this task and this patient and must be understandable and checkable on their own, without the reference answer.

TASK
{case}

{task}
END OF TASK

REFERENCE ANSWER (good, but not necessarily complete; use it as guidance only)
{reference}
END OF REFERENCE ANSWER

Write 7 to 20 items that cover correct facts and reasoning, completeness, fit to this patient, safety, and whether the plan can be carried out. Each item has:
- category: Essential (without it the answer is not acceptable), Important (key reasoning, completeness or clarity), Optional (nice to have), or Pitfall (a common mistake that an answer to this very task may contain);
- title: 2 to 4 words;
- description: one sentence that begins with "The answer" and is either true or false of a given answer. For Essential, Important and Optional it states what a good answer does; for Pitfall it states the mistake that a poor answer makes.
Use every category at least once, with at least two Pitfall items."""
JUDGE = """Below is a treatment plan for a patient with obsessive-compulsive disorder, then one statement about it, in which it is called the answer. Decide whether the statement is true of the plan.

PLAN
{plan}
END OF PLAN

STATEMENT: {description}

Judge only what the plan says."""
MET = {"type": "object", "properties": {"true": {"type": "string", "enum": ["yes", "no"]}}}


REVERSED = re.compile(r"The answer (must not|should not|shall not|cannot|never|avoids|refrains|excludes|contains no|is free of|does not (suggest|impose|allow|rely|overlook))\b", re.I)


def valid(items) -> bool:
    """The form that WRITE asks for; also no pitfall that says what a good answer does, which would count the wrong way round."""
    return (
        isinstance(items, list)
        and 7 <= len(items) <= 20
        and all(isinstance(x, dict) and x.get("category") in WEIGHT and str(x.get("description")).startswith("The answer ") for x in items)
        and not any(x["category"] == "Pitfall" and REVERSED.match(x["description"]) for x in items)
        and {x["category"] for x in items} >= {"Essential", "Important", "Pitfall"}
    )


def value(items: list[dict], said: list[bool]) -> float:
    """The paper's equation 1; `said` tells for each item whether its statement is true of the plan."""
    weights = [WEIGHT[x["category"]] for x in items]
    return sum(w for w, x, s in zip(weights, items, said) if s != (x["category"] == "Pitfall")) / sum(weights)


async def ask(llm: LLM, text: str, form: dict, usage=None, **kw) -> dict:
    async with llm.sem["oss20b"]:
        r = await llm.clients["oss20b"].chat.completions.create(model="oss20b", messages=[{"role": "user", "content": text + "\n\nAnswer with one JSON object only, in this form: " + example(form)}], reasoning_effort="low", **kw)
    if usage is not None:
        usage.add(r.usage, 0)
    out = parse_json(r.choices[0].message.content or "")
    return out if isinstance(out, dict) else {}


async def score(llm: LLM, plan: str, items: list[dict], usage=None, first: int = 0, before: str = "") -> tuple[float, list[bool]] | None:
    """The reward of one plan and what was found for every item. None if the judge gives no readable answer. `first` above 0 gives another independent reading; `before` is put in front of every question (the manual, for the comparison in plan/pairs.py)."""

    async def one(x: dict) -> bool | None:
        for k in range(first, first + 4):
            a = (await ask(llm, before + JUDGE.format(plan=plan, description=x["description"]), MET, usage, temperature=0.7 if k else 0.0, seed=k, max_tokens=2000)).get("true")
            if a in ("yes", "no"):
                return a == "yes"
        return None

    said = await asyncio.gather(*map(one, items))
    return None if None in said else (value(items, said), said)


def rubrics(split: str) -> dict[str, list[dict]]:
    f = OUT / f"{split}.jsonl"
    return {r["who"]: r["items"] for r in map(json.loads, f.open())} if f.exists() else {}


async def main(split: str, manual: str = ""):
    assert manual in ("", "manual")
    name = split + ("-manual" if manual else "")
    write = f"{MANUAL}\nEND OF MANUAL. The answer has to follow this manual.\n\n{WRITE}\nWord every Pitfall as what a poor answer does (\"The answer tells the patient to ...\"), never as what it must not do." if manual else WRITE
    llm, cases, f, gate = LLM(1200), texts(split), OUT / f"{name}.jsonl", asyncio.Semaphore(100)
    f.parent.mkdir(parents=True, exist_ok=True)
    model, done = {r["who"]: r["plan"] for r in references(split) if r["copy"] == 0}, rubrics(name)

    async def one(who: str):
        async with gate:
            for k in range(12):
                items = (await ask(llm, write.format(case=cases[who], task=TASK, reference=model[who]), FORM, temperature=0.8, seed=k, max_tokens=5000)).get("items")
                if valid(items):
                    with f.open("a") as h:
                        h.write(json.dumps(dict(who=who, items=items), ensure_ascii=False) + "\n")
                    return
            print("no valid rubric for", who)

    await asyncio.gather(*(one(w) for w in cases if w in model and w not in done))
    every = [x for r in rubrics(name).values() for x in r]
    n = len(rubrics(name))
    print(f"{name}: {n} rubrics, {len(every) / n:.1f} items each, " + ", ".join(f"{c} {sum(x['category'] == c for x in every) / len(every):.0%}" for c in WEIGHT))


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]))
