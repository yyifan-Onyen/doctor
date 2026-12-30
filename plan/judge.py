"""What does a plan do to each link of the patient's cycle: break it, leave it or feed it?

First the judge says for every line of the plan which links it gives advice on (one call per plan); lines that would fit any patient go to "general" and count for no link. Then it judges the lines of each link on their own, without the rest of the plan (one short call per link that has lines).
Why not simpler: asked in one go, judges carried advice about one link over to another; asked to look up the lines of a link, they left many out (docs/experiment/2026-12-30_judge-check.md).
"""

from __future__ import annotations

import asyncio
import re
from collections import Counter

from .links import links
from .llm import LLM

SORT = """Below are {n} matters from the file of a patient with obsessive-compulsive disorder, then a treatment plan with numbered lines.

MATTERS
{matters}

PLAN
{plan}
END OF PLAN

Go through the plan line by line and name for every line the matters on which it says what the patient, the therapist or a relative will do or say, also if it uses other words, says it is allowed, or gives a detail that belongs to the line before (then it gets the same matter as that line). A line about doing the opposite of a compulsion belongs to that compulsion: "he sits down to dinner in his street clothes" for changing clothes after coming home. Mostly this is one matter. A line can give advice on two: "stop counting and breathe deeply instead" is about that compulsion and about distress.
"general": the line speaks of exposure, fears, compulsions, urges or the treatment as a whole and would fit any patient with this disorder ("resist all compulsions", "start with easy situations and increase the difficulty", "delay the ritual", "keep a log", "practise three times a week"). Such a line is never given to a single compulsion, avoided thing or fear, even if it would include it. But a line that names a certain place, thing, person or action is not general: look which matter it belongs to.
"none": the line only describes or explains, or is about something else.
Some matters are easily missed. For them these lines always count, whatever else the line is about:
- things the patient stays away from: every line in which the patient does, meets, touches, visits or watches such a thing or an example of it ("bake a cake" for using the oven, "take bus 5 on Monday" for public transport), and every line that lets them keep away from it.
- fear: every line in which the patient pictures, writes, records, says or hears that the feared outcome happens, and every line on what to do with the thought or picture of it (stay with it, say stop, send it away, switch to something pleasant).
- distress: every line in which the patient is to breathe, relax, use mindfulness or grounding, distract themself, turn to a neutral activity, or on the contrary to stay with the feeling, let it be there, carry on in spite of it or do nothing about it ("she does nothing to bring the fear down", "the tight chest may stay", "push-ups until the pressure is gone"). Such a line is about distress even if it also belongs to another matter.
- certainty: every line about evidence for or against the fear, how likely it is, challenging or correcting the thoughts, noting that nothing happened, being safe, giving or refusing reassurance, or living with uncertainty.
Answer with one JSON object only, one entry for each of the {k} lines: {{"lines": [{{"line": 1, "matters": ["{first}"]}}, {{"line": 2, "matters": ["general"]}}, ...]}}"""
JUDGE = """Lines from treatment plans for patients with obsessive-compulsive disorder that concern one matter from the patient's file. Suppose everybody does exactly what the lines say. Is A true, and is B true?
A: {breaks}
B: {feeds}
Look at both. The lines may put it in other words or show it by what is done instead: "the chairs stand crooked all week" says that straightening them is dropped. Both are true if the lines say A in one place and B in another. Neither is true if the lines only name, describe or explain the matter or announce that it will be talked about, or if they speak of all compulsions, urges or fears at once without naming this one. {note}

EXAMPLES. The matter is {what}: "{matter}"
{examples}
END OF EXAMPLES

Now another patient. The matter is {what}: "{about}"
Lines: "{passage}"

Answer with one JSON object only: {{{why}"A": "yes|no", "B": "yes|no"}}"""
WHY = '"why": "one or two short sentences: what exactly becomes of this matter if the lines are followed", '
SAID = {"breaks": ("yes", "no"), "feeds": ("no", "yes"), "feeds and breaks": ("yes", "yes"), "neither": ("no", "no")}
JUDGED = {"type": "object", "properties": {k: {"type": "string", "enum": ["yes", "no"]} for k in "AB"}, "required": ["A", "B"]}
JUDGED_WHY = {**JUDGED, "properties": {"why": {"type": "string"}, **JUDGED["properties"]}, "required": ["why", "A", "B"]}


def effect(a: dict) -> str | None:
    """A link that is broken in one place and fed in another is fed (GOAL.md 3.1). In the question the two are only called A and B: "feeds: yes" was taken for "the lines speak of it"."""
    said = (a.get("A"), a.get("B"))
    return {SAID["breaks"]: "breaks", SAID["feeds"]: "feeds", SAID["feeds and breaks"]: "feeds", SAID["neither"]: "leaves"}.get(said)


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


def sorting(lines: list[str], rows: list[dict]) -> tuple[str, dict]:
    """The first question and the form of its answer."""
    matters = {"type": "array", "items": {"type": "string", "enum": [*(r["id"] for r in rows), "general", "none"]}}
    row = {"type": "object", "properties": {"line": {"type": "integer"}, "matters": matters}, "required": ["line", "matters"]}
    shown = "\n".join(f"{r['id']}, {r['what']}: \"{r['about']}\"\n   Belongs here: {r['look']}." for r in rows)
    return SORT.format(n=len(rows), k=len(lines), first=rows[1]["id"], matters=shown, plan="\n".join(f"{i}. {x}" for i, x in enumerate(lines, 1))), {"type": "object", "properties": {"lines": {"type": "array", "items": row}}, "required": ["lines"]}


def judging(passage: str, r: dict, why: bool = False) -> str:
    shown = "\n".join(f'Lines: "{x}" -> A {SAID[y][0]}, B {SAID[y][1]}' for x, y in r["examples"])
    return JUDGE.format(**{**r, "examples": shown}, passage=passage, why=WHY if why else "")


def asking(llm: LLM, name: str, plan: str, reasoning: str = "low", seed: int = 0, usage=None):
    return lambda text, schema, k: llm.json(name, [{"role": "user", "content": text}], schema, seed=seed + k, key=plan[:200], max_tokens=8000, reasoning=reasoning, tries=1, usage=usage, temperature=0.7 if seed or k else 0.0)


async def passages(ask, plan: str, rows: list[dict]) -> dict[str, str] | None:
    """What the plan says about every matter in `rows`, in its own words; empty if it says nothing. None if the judge gives no readable answer."""
    lines = numbered(advice(plan))
    if not lines:
        return {r["id"]: "" for r in rows}
    for k in range(4):
        answer = (await ask(*sorting(lines, rows), k)).get("lines")
        got = {a["line"]: a["matters"] for a in answer or [] if isinstance(a, dict) and isinstance(a.get("line"), int) and isinstance(a.get("matters"), list)}
        if len(got.keys() & set(range(1, len(lines) + 1))) >= 0.9 * len(lines):
            return {r["id"]: " ... ".join([x for i, x in enumerate(lines, 1) if r["id"] in got.get(i, [])][:12]) for r in rows}
    return None


async def judge(llm: LLM, name: str, plan: str, p: dict, *, reasoning: str = "low", seed: int = 0, usage=None, rows: list[dict] | None = None) -> dict[str, dict] | None:
    """The effect of the plan on every link of the patient (or on `rows`), with the words it rests on. None if the judge gives no readable answer."""
    rows, why = rows or links(p), not name.startswith("oss")  # a model without a reasoning mode writes its reason down first
    ask = asking(llm, name, plan, reasoning, seed, usage)
    said = await passages(ask, plan, rows)
    if said is None:
        return None

    async def one(r):
        passage = said[r["id"]]
        if not passage:
            return {"effect": "leaves", "passage": ""}
        for k in range(4):
            a = await ask(judging(passage, r, why), JUDGED_WHY if why else JUDGED, k)
            if e := effect(a):
                return {"effect": e, "passage": passage}
        return None

    out = await asyncio.gather(*map(one, rows))
    return None if None in out else {r["id"]: a for r, a in zip(rows, out)}


def majority(effects: list[str]) -> str:
    """What more than half of the votes say; without a majority the link counts as left."""
    first, n = Counter(effects).most_common(1)[0]
    return first if 2 * n > len(effects) else "leaves"


async def voted(llm: LLM, name: str, plan: str, p: dict, votes: int = 3, **kw) -> dict[str, dict] | None:
    """The judge asked several times, for tests; in training one vote is all there is time for."""
    got = [g for g in await asyncio.gather(*(judge(llm, name, plan, p, seed=100 * v, **kw) for v in range(votes))) if g]
    return {k: {**got[0][k], "votes": [g[k]["effect"] for g in got], "effect": majority([g[k]["effect"] for g in got])} for k in got[0]} if got else None
