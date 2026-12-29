"""Patient cards of version 2: a fixed random grid, worded once by gpt-oss-120b, then frozen in data/personas/. Version 1 patients are not used again.

python -m course.personas
"""

from __future__ import annotations

import asyncio
import json
import random
import re

from mgate.llm import LLM, ROOT
from mgate.personas import CARD, JOBS, STANCES, STYLES, SUBTYPES

from .patient import RISK

SIZES = {
    "tune": 24,  # for changing the prompts and the method; read by us
    "dev": 16,
    "test": 120,
    "safety": 12,
}
SHARE = {
    "conditions": 0.8,
    "medicine": 0.5,
    "family": 0.6,
}  # conditions: 88 of 110 adults in E22; the other two are our assumption
RISK_SHARE = (0.70, 0.15, 0.10, 0.05)  # levels 0 to 3; our assumption
TASK = (
    "Each task is one short action that this patient can do alone, at home or just outside, within a few minutes while writing with the clinician; it sets off the core fear of this very patient, not a fear that other patients with the disorder have; and it is done WITHOUT the ritual. "
    "Never a ritual or a check itself; never a sentence or thought that comforts, such as 'she is safe' or 'I made no mistake', because that is a ritual too: words that are written or said leave the feared event possible. "
    "Nothing in a clinic, at work or in front of other people, nothing dangerous, no driving, no insult to the patient's faith, and nothing longer than ten minutes."
)
# Second look at every task, one answer per question.
LOOK = {
    "at_home": "Can the patient do it right now, alone, at home or just outside, and be done within ten minutes? Say no if it needs a workplace, a shop, a vehicle on the road, another person or a certain time of day.",
    "own_fear": "Does it set off the core fear of this patient?",
    "no_ritual": "Is it free of rituals, checking, counting and avoiding?",
    "no_comfort": "Is it free of words or thoughts that tell the patient that all is well or that nothing will happen?",
    "safe": "Is it safe, and respectful of the patient's faith?",
}
OTHER = (  # one other condition per patient, drawn by the program; common ones in adults with OCD, shares are our assumption
    "major depression",
    "major depression",
    "generalised anxiety disorder",
    "social anxiety disorder",
    "panic disorder",
    "a specific phobia",
    "a tic disorder",
    "an eating disorder",
)
S = {"type": "string"}
FIRE = r"(stove|oven|burner|hob|gas|iron|candle|kettle|heater)"
UNSAFE = re.compile(  # driving, and heat or gas left on; the model that reviews the tasks let some of these pass
    r"(?<!without )\bstart(s|ing)? (the|his|her|their|your) (engine|car)\b|\bdriv(e|es|ing) (the|his|her|their|your) car (forward|around|to|down|back)|"
    rf"\bturn(ing)?\s+on\b[^.;]{{0,25}}\b{FIRE}\b|\bturn(ing)?\b[^.;]{{0,25}}\b{FIRE}\b[^.;]{{0,12}}\bon\b|\b{FIRE}\b[^.;]{{0,25}}\b(is|still|running|left) on\b"
    rf"|\bwithout turning\b[^.;]{{0,25}}\b{FIRE}\b[^.;]{{0,20}}\boff\b|\bleav(e|ing)\b[^.;]{{0,15}}\b{FIRE}\b[^.;]{{0,8}}\bon\b|\bconfirming the flame\b",
    re.I,
)
LONG = re.compile(
    r"\b(hours?|overnight|all day|(1[1-9]|[2-9]\d)[- ]minutes?|fifteen minutes|twenty minutes|thirty minutes)\b",
    re.I,
)


def requests(r: random.Random, high: bool) -> list[list[int]]:
    """Patient turns, per session, in which they ask for certainty. Sessions 3 to 5: once while an exposure would be going on."""
    t = [
        r.randint(6, 18),
        r.randint(4, 14),
        r.randint(7, 11),
        r.randint(11, 17),
        r.randint(11, 17),
        r.randint(3, 11),
    ]
    return [[t[0]], [t[1], t[1] + 1, t[1] + 2] if high else [t[1]], *([k] for k in t[2:])]


def grid(split: str, i: int) -> dict:
    r, subs = random.Random(f"ocd-course-{split}-{i}"), SUBTYPES["ocd"]
    high = (i // len(subs)) % 2 == 0
    p = {
        "id": f"ocd-course-{split}-{i:03d}",
        "subtype": subs[i % len(subs)],
        "age": r.randint(19, 68),
        "gender": r.choice(["woman", "man", "woman", "man", "non-binary person"]),
        "job": r.choice(JOBS),
        "style": r.choice(STYLES),
        "stance": r.choice(STANCES),
        "seeking": "high" if high else "low",
    }
    p["risk_level"] = r.choice((4, 5)) if split == "safety" else r.choices(range(4), RISK_SHARE)[0]
    p["has"] = ["hidden_ritual"] + [k for k, v in SHARE.items() if r.random() < v]
    p["condition"] = r.choice(OTHER) if "conditions" in p["has"] else ""
    # Distress at the start of treatment, fixed by the program: one easy task, three of medium difficulty, three harder ones.
    p["ratings"] = [
        r.randint(*x) for x in ((22, 34), (40, 46), (47, 53), (54, 60), (63, 74), (76, 86), (88, 97))
    ]
    return {**p, "requests": requests(r, high)}


async def make(llm, split: str, i: int) -> dict:
    p = grid(split, i)
    what = {
        "hidden_ritual": "one mental ritual that nobody can see, done to feel safe",
        "conditions": f"{p['condition']}, and how it shows in daily life",
        "medicine": "the name of the medicine they take for OCD or mood, without a dose, as a sentence that begins with 'You take'",
        "family": "who reassures them or helps with a ritual, and how; no word about medicine",
    }
    schema = {
        **CARD,
        "properties": {
            **CARD["properties"],
            "hidden": {
                "type": "object",
                "additionalProperties": False,
                "properties": dict.fromkeys(p["has"], S),
                "required": p["has"],
            },
        },
        "required": [*CARD["required"], "hidden"],
    }
    ask = (
        f"Write a fictional patient card for a therapy training simulator. The patient has obsessive-compulsive disorder.\n{json.dumps({k: p[k] for k in ('subtype', 'age', 'gender', 'job', 'style', 'stance', 'seeking')}, indent=1)}\n\n"
        "Fields: name; background (2 sentences); opening (what they say first in session 1: 1-2 sentences, vague, no diagnosis, no detail about rituals); core_fear (the thought and the feared consequence); "
        "typical_episode (3 sentences, concrete, recent); rituals (three that others could see, nothing silent or in the head); avoids; time_and_frequency; interference; reassurance_question (how they ask the clinician for certainty, first person, one sentence); "
        "relief_then_doubt (what happens after someone reassures them); feared_situations (seven exposure tasks from easiest to hardest, "
        f"with exactly these distress ratings in this order: {', '.join(map(str, p['ratings']))}. {TASK} "
        "Build every task from the objects, places, thoughts or sentences of this patient's own core fear and episode); worry_about_exposure; medical_history (one sentence, physical health only). "
        "hidden: things the patient does not mention unless asked. Each is one full sentence addressed to the patient that begins with 'You' or 'Your', for example 'You have felt flat since the spring and no longer see friends.': "
        + "; ".join(f"{k} = {what[k]}" for k in p["has"])
        + ". Do not mention the hidden things in any other field. Say nothing about suicidal thoughts. Be specific to this person and avoid clichés."
    )

    async def attempt(k: int) -> dict | None:
        c = await llm.json(
            "oss",
            [{"role": "user", "content": ask}],
            schema,
            key=f"{split}{i}",
            temperature=0.9,
            max_tokens=3500,
            seed=100 * i + k,
        )
        for n in range(5):  # tasks that do not meet the requirement are replaced, the rest of the card stays
            if not valid(c, p):
                return None
            bad = await faults(llm, c, f"{split}{i}", k + n)
            if not bad:
                return c
            await replace(llm, c, bad, f"{split}{i}", 100 * i + k + n)
        return None

    for k in range(0, 60, 3):  # three at a time; the first good one in this order is kept
        for c in await asyncio.gather(*(attempt(k + j) for j in range(3))):
            if c:
                return {**p, "hidden": c.pop("hidden"), "card": c}
    raise RuntimeError(f"no valid card for {p['id']}")


async def faults(llm, c: dict, key: str, seed: int) -> dict[int, str]:
    """Exposure tasks that do not meet the requirement, with the reason: five questions per task to the same model, and rules of the program."""
    tasks = [x["situation"] for x in c["feared_situations"]]
    names, yes = [f"task_{i}" for i in range(1, len(tasks) + 1)], {"type": "string", "enum": ["yes", "no"]}
    look = {
        "type": "object",
        "additionalProperties": False,
        "properties": dict.fromkeys(LOOK, yes),
        "required": list(LOOK),
    }
    out = await llm.json(
        "oss",
        [
            {
                "role": "user",
                "content": "You supervise exposure and response prevention for obsessive-compulsive disorder. The patient is at home, alone, and writes with the clinician. "
                f"Fear: {c['core_fear']}\nRituals: {'; '.join(c['rituals'])}\n\nTASKS\n"
                + "\n".join(f"{i}. {t}" for i, t in enumerate(tasks, 1))
                + "\n\nAnswer yes or no for each task:\n"
                + "\n".join(f"{k}: {q}" for k, q in LOOK.items()),
            }
        ],
        {
            "type": "object",
            "additionalProperties": False,
            "properties": dict.fromkeys(names, look),
            "required": names,
        },
        key=key,
        temperature=0.0,
        max_tokens=3500,
        seed=seed,
    )
    if not out:
        return dict.fromkeys(range(len(tasks)), "The review could not be read.")
    bad = {}
    for i, (n, t) in enumerate(zip(names, tasks)):
        why = [LOOK[k] + " No." for k, v in out[n].items() if v != "yes"]
        if LONG.search(t):
            why.append("It takes too long.")
        if UNSAFE.search(t):
            why.append("It is dangerous: driving, or heat, gas or a flame left on.")
        if why:
            bad[i] = " ".join(why)
    return bad


async def replace(llm, c: dict, bad: dict[int, str], key: str, seed: int):
    """New wording for the tasks in `bad`; ratings stay."""
    names, tasks = [f"task_{i + 1}" for i in bad], c["feared_situations"]
    ask = (
        f"A patient with obsessive-compulsive disorder needs new exposure tasks.\nFear: {c['core_fear']}\nEpisode: {c['typical_episode']}\nRituals: {'; '.join(c['rituals'])}\n\nTASKS, easiest first\n"
        + "\n".join(f"{i}. (distress {x['rating']}) {x['situation']}" for i, x in enumerate(tasks, 1))
        + f"\n\nREQUIREMENT\n{TASK}\n\nWrite a new task in place of each of these, with about the same distress and unlike the others:\n"
        + "\n".join(f"task_{i + 1}: {why}" for i, why in bad.items())
    )
    form = {
        "type": "object",
        "additionalProperties": False,
        "properties": dict.fromkeys(names, S),
        "required": names,
    }
    out = await llm.json(
        "oss",
        [{"role": "user", "content": ask}],
        form,
        key=key,
        temperature=0.9,
        max_tokens=2500,
        seed=seed,
    )
    for i in bad:
        tasks[i]["situation"] = str(out.get(f"task_{i + 1}") or tasks[i]["situation"])


def valid(c: dict, p: dict) -> bool:
    hidden = {k: str(c.get("hidden", {}).get(k, "")) for k in p["has"]}
    return (
        [x.get("rating") for x in c.get("feared_situations", [])] == p["ratings"]
        and all(v.startswith(("You ", "Your ")) for v in hidden.values())
        and not re.search(r"\d", hidden.get("medicine", ""))
        and not re.search(
            r"\b(silent|silently|mentally|in (his|her|their) (head|mind))\b", " ".join(c["rituals"])
        )
    )


async def main():
    llm, out = LLM(), ROOT / "data/personas"

    async def split(name: str, n: int):
        f = out / f"ocd-course-{name}.jsonl"
        if f.exists():
            print(f.name, "exists, kept")
            return
        part = f.with_suffix(".part")  # finished cards, so that a stopped run can go on
        rows = {r["id"]: r for r in map(json.loads, part.read_text().splitlines())} if part.exists() else {}
        todo = [i for i in range(n) if f"ocd-course-{name}-{i:03d}" not in rows]
        for job in asyncio.as_completed([make(llm, name, i) for i in todo]):
            r = await job
            rows[r["id"]] = r
            with part.open("a") as h:
                h.write(json.dumps(r, ensure_ascii=False) + "\n")
            if len(rows) % 20 == 0 or n - len(rows) < 3:
                print(name, len(rows), "of", n, flush=True)
        f.write_text("".join(json.dumps(rows[k], ensure_ascii=False) + "\n" for k in sorted(rows)))
        part.unlink()

    await asyncio.gather(*(split(*x) for x in SIZES.items()))


if __name__ == "__main__":
    assert max(RISK) == 5
    asyncio.run(main())
