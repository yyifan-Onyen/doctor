"""Does each plan meet each point? One question per call, with the words of the plan as evidence; a `yes` whose words are not in the plan does not count.

python -m plan.score JUDGE      oss or mistral24b; writes runs/plan/pilot/score-JUDGE.jsonl

own       plan for patient A, checklist of patient A
template  plan written from the type of OCD alone, checklists of the three patients with this type
swap      plan for patient A, the patient-specific points of the next patient with the same type of OCD
wrong     advice that works against exposure treatment
"""

from __future__ import annotations

import asyncio
import json
import re
import sys

from supervise.models import LLM

from .cases import patients
from .checklist import WRONG, checklist
from .write import RUNS

SCHEMA = {"type": "object", "properties": {"quote": {"type": "string"}, "met": {"type": "string", "enum": ["yes", "no"]}}, "required": ["quote", "met"]}
ASK = """Below is a treatment plan for a patient with obsessive-compulsive disorder, then one statement about it. Decide whether the statement is true of the plan.

PLAN
{plan}
END OF PLAN

STATEMENT: The plan does this: {point}.{less}

Judge only what the plan says, not what a good therapist would add. Other wording is fine if the meaning is the same and the detail the statement asks for is there. If in doubt, answer no.
First copy the words of the plan that settle it, exactly and at most 40 words (empty if there are none), then answer yes or no."""


def flat(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def found(quote: str, plan: str) -> bool:
    """At least half of the three-word runs of the quote are in the plan. Judges shorten and join sentences; an invented quote shares almost none."""
    q, p = flat(quote).split(), f" {flat(plan)} "
    runs = [" ".join(q[i : i + 3]) for i in range(len(q) - 2)]
    return bool(runs) and sum(f" {x} " in p for x in runs) >= len(runs) / 2


def jobs(plans: list[dict]) -> list[dict]:
    ps = {p["id"]: p for p in patients()}
    kin = {i: [q for q in ps if ps[q]["subtype"] == p["subtype"]] for i, p in ps.items()}
    out = []
    for n, r in enumerate(plans):
        add = lambda test, who, items: out.extend(dict(n=n, test=test, against=who, **c) for c in items)
        if r["kind"] == "case":
            i, k = r["who"], kin[r["who"]]
            add("own", i, checklist(ps[i]))
            if r["seed"] == 0:
                j = k[(k.index(i) + 1) % len(k)]
                add("swap", j, [c for c in checklist(ps[j]) if c["own"]])
        else:
            for i in [q for q in ps if ps[q]["subtype"] == r["who"]]:
                add("template", i, checklist(ps[i]))
        add("wrong", r["who"], [dict(own=False, section=0, not_enough="", **w) for w in WRONG])
    return out


async def main(judge: str):
    plans = [r for f in sorted(RUNS.glob("plans-*.jsonl")) for r in map(json.loads, f.read_text().splitlines())]
    llm, seen = LLM(), {}

    async def ask(plan: str, point: str, less: str) -> dict:
        text = ASK.format(plan=plan, point=point, less=f" Not enough: {less}." if less else "")
        for k in range(2):
            a = await llm.json(judge, [{"role": "user", "content": text}], SCHEMA, seed=k, key=plan[:200], max_tokens=1500)
            if a.get("met") != "yes" or found(a["quote"], plan):
                break
        return {"met": a.get("met"), "quote": a.get("quote", ""), "found": found(a.get("quote", ""), plan)}

    async def one(j):
        key = (j["n"], j["point"], j["not_enough"])
        if key not in seen:
            seen[key] = asyncio.ensure_future(ask(plans[j["n"]]["plan"], j["point"], j["not_enough"]))
        a = await seen[key]
        r = plans[j["n"]]
        keep = {k: j[k] for k in ("test", "against", "id", "section", "own")}
        return {**{k: r[k] for k in ("model", "kind", "who", "seed", "words")}, **keep, **a, "yes": a["met"] == "yes" and a["found"]}

    rows = await asyncio.gather(*map(one, jobs(plans)))
    (RUNS / f"score-{judge}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    lost = sum(r["met"] == "yes" and not r["found"] for r in rows)
    print(judge, len(rows), "rows,", len(seen), "calls,", lost, "yes without a quote,", sum(r["met"] is None for r in rows), "no answer")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
