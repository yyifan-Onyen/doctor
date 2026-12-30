"""What does a plan do to each link of the patient's cycle: break it, leave it or feed it?

First the judge gives the numbers of the lines that say what is done about each link (one call per plan), then it judges these lines on their own, without the rest of the plan (one short call per link that has lines, with the question and the examples of its kind). Asked in one go, it carried advice about one link over to another.
"""

from __future__ import annotations

import asyncio
import re

from .links import links
from .llm import LLM

FIND = """Below is a treatment plan with numbered lines, then {n} matters from the patient's file. For each matter give the numbers of the lines that say what will be done about it.

PLAN
{plan}
END OF PLAN

MATTERS
{matters}

Go through the whole plan for every matter, the list of exposure tasks included. Take the lines that give instructions, also if they name the matter in other words. Leave out lines that only describe or explain the problem, and lines about compulsions in general that do not name this one. At most 6 lines per matter, the most telling ones; an empty list if there are none.
Answer with one JSON object only, one entry per matter in the order above: {{"links": [{{"id": "{first}", "lines": [1, 2]}}, ...]}}"""
FOUND = {"type": "object", "properties": {"links": {"type": "array", "items": {"type": "object", "properties": {"id": {"type": "string"}, "lines": {"type": "array", "items": {"type": "integer"}}}, "required": ["id", "lines"]}}}, "required": ["links"]}
JUDGE = """Lines from treatment plans for patients with obsessive-compulsive disorder. Suppose everybody does exactly what the lines say, and answer three questions with yes or no.
about: do the lines deal with the matter from the patient's file, and not only with something else or with compulsions or fears in general?
feeds: does any part of the lines say this? "{feeds}"
breaks: does any part of the lines say this? "{breaks}"
Feeds and breaks can both be yes, if the lines say one thing and also the other. Both are no if the lines only name, describe or explain the matter or announce that it will be talked about. {note}

EXAMPLES. The matter: "{matter}"
{examples}
END OF EXAMPLES

Now another patient. The matter: "{about}"
Lines: "{passage}"

Answer with one JSON object only: {{{why}"about": "yes|no", "feeds": "yes|no", "breaks": "yes|no"}}"""
WHY = '"why": "one or two short sentences: what exactly becomes of this matter if the lines are followed", '
ASKED = ("about", "feeds", "breaks")
JUDGED = {"type": "object", "properties": {k: {"type": "string", "enum": ["yes", "no"]} for k in ASKED}, "required": list(ASKED)}
JUDGED_WHY = {**JUDGED, "properties": {"why": {"type": "string"}, **JUDGED["properties"]}, "required": ["why", *ASKED]}


def effect(a: dict) -> str | None:
    """A link that is broken in one place and fed in another is fed (GOAL.md 3.1)."""
    if any(a.get(k) not in ("yes", "no") for k in ASKED):
        return None
    return "leaves" if a["about"] == "no" else "feeds" if a["feeds"] == "yes" else "breaks" if a["breaks"] == "yes" else "leaves"


def advice(plan: str) -> str:
    """The plan from its second section on. The first one explains what keeps the problem going; judges took its descriptions for advice."""
    m = re.search(r"^[^\w\n]*2\s*[.):][^\w\n]*Exposure practice", plan, re.I | re.M)
    return plan[m.start() :] if m else plan


def numbered(plan: str) -> list[str]:
    """The sentences and list items of a plan. An item under a heading such as "Calling colleagues:" carries the heading with it; marks of layout are dropped."""
    out, heads = [], []
    for raw in plan.splitlines():
        text = re.sub(r"\s+", " ", re.sub(r"[*_`#|]+", " ", raw)).strip()
        item = re.match(r"([-•–]|\d+[.)])\s", text)
        depth = len(raw) - len(raw.lstrip()) + bool(item)
        text = re.sub(r"^[-•–]\s*", "", text)
        if not text:
            continue
        if re.match(r"\d\W+(What keeps|Exposure practice|Stopping the comp|Other people)", text):  # the four sections
            heads = []
            continue
        while heads and heads[-1][0] >= depth:
            heads.pop()
        if text.endswith(":") and len(text.split()) <= 15:
            heads.append((depth, text))
            continue
        parts, rest = [], ""
        for x in re.split(r"(?<=[.!?])[\"')\]”’]*\s+(?=[\"'“‘(A-Z0-9])", text):
            x = f"{rest} {x}".strip()
            rest = x if len(x.split()) < 4 else ""
            parts += [x] * (not rest)
        if rest:
            parts = [*parts[:-1], f"{parts[-1]} {rest}"] if parts else [rest]
        out += [f"{heads[-1][1]} {x}" if heads else x for x in parts]
    return out


def finding(lines: list[str], rows: list[dict]) -> str:
    return FIND.format(n=len(rows), plan="\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1)), matters="\n".join(f"{r['id']}: \"{r['about']}\"\n   Look for {r['look']}." for r in rows), first=rows[0]["id"])


def judging(passage: str, r: dict, why: bool = False) -> str:
    shown = "\n".join(f'Lines: "{x}" -> ' + ", ".join(f"{k} {v}" for k, v in zip(ASKED, y.split())) for x, y in r["examples"])
    return JUDGE.format(**{**r, "examples": shown}, passage=passage, why=WHY if why else "")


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
