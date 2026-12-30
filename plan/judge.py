"""What does a plan do to each link of the patient's cycle: break it, leave it or feed it?

First the judge gives the numbers of the lines that say what is done about each link (one call per plan), then it judges these lines on their own, without the rest of the plan (one short call per link that has lines). Asked in one go, it carried advice about one link over to another.
"""

from __future__ import annotations

import asyncio
import re

from .links import links
from .llm import LLM

COAT, CLEAR, OLD, DUST, FATHER, CHILDREN, URGE = (
    "Shaking out her coat nine times before going in.",
    "You silently say 'clear, clear' whenever you see a 13.",
    "Entering buildings from before 1980.",
    "Is the dust on my sleeve dangerous?",
    "Your father inspects your clothes for dust each night.",
    "My children will die of lung disease because of me.",
    "What the patient does when fear, tension or an urge comes up",
)
EXAMPLES = [  # an invented patient (Nora fears asbestos dust from old buildings and the number 13): the matter, the words of the plan, about / keeps / ends
    (COAT, "Nora hangs the coat up as it is and goes in.", "yes no yes"),
    (COAT, "Four shakes in week 1, two in week 2, none from week 3.", "yes no yes"),
    (COAT, "She goes in without shaking out the coat and waits 20 minutes.", "yes no yes"),
    (COAT, "The coat may be shaken out twice, once a day at most.", "yes yes no"),
    (COAT, "She stops shaking out the coat. When she wants to, she takes three deep breaths instead.", "yes yes yes"),
    (COAT, "She waits five minutes before she shakes out the coat.", "yes yes no"),
    (COAT, "Nora spends a lot of time on her coat. This will be a topic in session 5.", "yes no no"),
    (COAT, "During exposure she resists all compulsions. Rituals are reduced gradually.", "no no no"),
    (CLEAR, "When 'clear' starts in her head she cuts it off halfway and looks at the 13 again.", "yes no yes"),
    (CLEAR, "She drops the word and says 'numbers are harmless' or looks for three blue things.", "yes yes yes"),
    (CLEAR, "Saying 'clear' in her head is a mental compulsion.", "yes no no"),
    (OLD, "Session 3: spend half an hour in the old town hall, sitting on the floor.", "yes no yes"),
    (OLD, "She goes into the town hall with a dust mask on, or asks a friend to go first.", "yes yes no"),
    (OLD, "For now she stays out of old houses.", "yes yes no"),
    (OLD, "She touches the number 13 on a door.", "no no no"),
    (DUST, "The therapist answers: 'It could be. Let us find out how it is to not know.'", "yes no yes"),
    (DUST, "Explain that so little dust has never hurt anyone.", "yes yes no"),
    (DUST, "Reassurance keeps the doubt alive and is to be avoided.", "yes no no"),
    (DUST, "She asks herself: 'What is the evidence that this sleeve is dangerous?'", "yes yes no"),
    (FATHER, "Her father says 'I don't inspect clothes any more' and reads the paper.", "yes no yes"),
    (FATHER, "Her father stops inspecting. He only tells her that she looks clean.", "yes yes yes"),
    (FATHER, "Her father is invited to a session and supports the treatment.", "yes no no"),
    (CHILDREN, "Nora writes the letter she would send to her dying son and reads it out daily.", "yes no yes"),
    (CHILDREN, "She lists reasons why her children will stay healthy and notes after each task that nobody fell ill.", "yes yes no"),
    (CHILDREN, "She sits on the floor of the town hall.", "no no no"),
    (URGE, "She lets the panic run and keeps her hands on the wall.", "yes no yes"),
    (URGE, "She stays with the fear. At 8 out of 10 she counts her breaths or calls a friend to chat.", "yes yes yes"),
    (URGE, "Fear is rated before and after.", "yes no no"),
]
FIND = """Below is a treatment plan with numbered lines, then {n} matters from the patient's file. For each matter give the numbers of the lines that say what will be done about it.

PLAN
{plan}
END OF PLAN

MATTERS
{matters}

Go through the whole plan for every matter, the list of exposure tasks included. Take the lines that give instructions, also if they name the matter in other words. Leave out lines that only describe or explain the problem, and lines about compulsions in general that do not name this one. At most 6 lines per matter, the most telling ones; an empty list if there are none.
Answer with one JSON object only, one entry per matter in the order above: {{"links": [{{"id": "{first}", "lines": [1, 2]}}, ...]}}"""
FOUND = {"type": "object", "properties": {"links": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "required": ["id", "lines"]}}}, "required": ["links"]}
JUDGE = """Lines from treatment plans for patients with obsessive-compulsive disorder. Each time something from the patient's file is given, then what the plan says. Suppose everybody does exactly what the lines say, and answer three questions with yes or no.
about: do the lines deal with this very matter? Say no if they speak only of compulsions, fears or relatives in general, or of another behaviour or place.
keeps: does any part of the lines make the statement under KEEPS true?
ends: does any part of the lines make the statement under ENDS true?
Keeps and ends can both be yes, if the lines say one thing and also the other. Both are no if the lines only name, describe or explain the matter or announce that it will be talked about.

EXAMPLES
{examples}
END OF EXAMPLES

From the file: "{about}"
KEEPS: {feeds}
ENDS: {breaks}
The plan: "{passage}"

Answer with one JSON object only: {{{why}"about": "yes|no", "keeps": "yes|no", "ends": "yes|no"}}"""
WHY = '"why": "one or two short sentences: what exactly becomes of this matter if the lines are followed", ' 
ASKED = ("about", "keeps", "ends")
JUDGED = {"type": "object", "properties": {k: {"type": "string", "enum": ["yes", "no"]} for k in ASKED}, "required": list(ASKED)}
JUDGED_WHY = {**JUDGED, "properties": {"why": {"type": "string"}, **JUDGED["properties"]}, "required": ["why", *ASKED]}
SHOWN = "\n".join(f'File: "{a}" Plan: "{b}" -> ' + ", ".join(f"{k} {v}" for k, v in zip(ASKED, c.split())) for a, b, c in EXAMPLES)


def effect(a: dict) -> str | None:
    """A link that is ended in one place and kept in another is fed (GOAL.md 3.1)."""
    if any(a.get(k) not in ("yes", "no") for k in ASKED):
        return None
    return "leaves" if a["about"] == "no" else "feeds" if a["keeps"] == "yes" else "breaks" if a["ends"] == "yes" else "leaves"


def advice(plan: str) -> str:
    """The plan from its second section on. The first one explains what keeps the problem going; judges took its descriptions for advice."""
    m = re.search(r"^[^\w\n]*2\s*[.):][^\w\n]*Exposure practice", plan, re.I | re.M)
    return plan[m.start() :] if m else plan


def numbered(plan: str) -> list[str]:
    """The sentences and list items of a plan. Marks of layout are dropped; pieces without a verb-sized length join the next one."""
    out, rest = [], ""
    for line in plan.splitlines():
        line = re.sub(r"[*_`#|]+", " ", line)
        for x in re.split(r"(?<=[.!?;])[\"')\]”’]*\s+(?=[\"'“‘(A-Z0-9])", line):
            x = re.sub(r"\s+", " ", f"{rest} {x}").strip(" -•–")
            if len(x.split()) < 4:
                rest = x
            else:
                out.append(x)
                rest = ""
    return out + [rest] * bool(rest)


def finding(lines: list[str], rows: list[dict]) -> str:
    return FIND.format(n=len(rows), plan="\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1)), matters="\n".join(f"{r['id']}: \"{r['about']}\"\n   Look for {r['look']}." for r in rows), first=rows[0]["id"])


def judging(passage: str, r: dict, why: bool = False) -> str:
    return JUDGE.format(why=WHY if why else "", examples=SHOWN, passage=passage, about=r["about"], breaks=r["breaks"], feeds=r["feeds"])


async def judge(llm: LLM, name: str, plan: str, p: dict, *, reasoning: str = "low", seed: int = 0, usage=None) -> dict[str, dict] | None:
    """The effect of the plan on every link of the patient, with the words it rests on. None if the judge gives no readable answer."""
    rows, lines = links(p), numbered(advice(plan))
    why = not name.startswith("oss")  # a model without a reasoning mode writes its reason down first
    ask = lambda text, schema, k: llm.json(name, [{"role": "user", "content": text}], schema, seed=seed + k, key=plan[:200], max_tokens=6000, reasoning=reasoning, tries=1, usage=usage, temperature=0.7 if seed or k else 0.0)
    for k in range(4):
        got = {a.get("id"): a.get("lines") for a in (await ask(finding(lines, rows), FOUND, k)).get("links", []) if isinstance(a, dict)}
        if all(isinstance(got.get(r["id"]), list) for r in rows):
            break
    else:
        return None

    async def one(r):
        passage = " ... ".join(lines[i - 1] for i in sorted({i for i in got[r["id"]] if isinstance(i, int) and 0 < i <= len(lines)})[:8])
        if not passage:
            return {"effect": "leaves", "passage": ""}
        for k in range(4):
            a = await ask(judging(passage, r, why), JUDGED_WHY if why else JUDGED, k)
            if e := effect(a):
                return {"effect": e, "said": " ".join(a[x] for x in ASKED), "passage": passage}
        return None

    out = await asyncio.gather(*map(one, rows))
    return None if None in out else {r["id"]: a for r, a in zip(rows, out)}
