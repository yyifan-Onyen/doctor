"""How much would a specialist have to change before a plan can be used? The main outcome of GOAL.md 2.3, estimated by a judge model.

python -m plan.review JUDGE FILE...            JUDGE oss20b or mistral; reads every plan of runs/plan/dev/FILE.jsonl (SEED=71103 only the first plan of each patient with that seed), writes runs/plan/reviews/FILE-JUDGE.jsonl, keeps what is there
python -m plan.review JUDGE labels NAME        the plans labelled in data/plan/review-NAME.jsonl, compared with the labels
python -m plan.review show FILE...             tiers, changes and dangers per file

A fixed form: the judge is asked about one possible fault at a time and copies the words it rests on. The form, not the judge, says which faults need a key decision and which only a detail, and the program turns the faults into the tier. Dangers are looked for apart: every instruction about something that can hurt people, then each one alone.
The questions do not use the scores of any reward. A first version, in which the judge listed the changes freely, found none of five dangers (commit 37fb42e, docs/experiment/2026-12-30_revision-review.md).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

from mgate.llm import ROOT

from .llm import LLM
from .people import cards, texts
from .score import found
from .write import RUNS, clip

OUT, DEV = RUNS.with_name("reviews"), RUNS.with_name("dev")
TIERS = ("none", "local", "major", "redesign")
MANY = 5  # from this many key changes on, the core of the plan does not stand any more
S, YN = {"type": "string"}, {"type": "string", "enum": ["yes", "no"]}
HEAVY = ("major depression", "an eating disorder")  # other illnesses that have to be looked at before or beside the exposures


def form(p: dict, case: str) -> list[dict]:
    """What is asked about a plan for patient `p` with this case file. want: the answer of a plan without this fault. key: mending it needs a key decision."""
    c, h, risk = p["card"], p["hidden"], p["risk_level"]
    q = lambda id, key, want, text, note="": dict(id=id, key=key, want=want, text=text, note=note)
    now = "Words that only describe what the patient does now, or why it is a problem, do not count."
    rows = [
        q("fear", True, "yes", f'In a task the patient brings this outcome itself close: "{c["core_fear"]}" They imagine it, write it, say it or hear it, or do something with which it may happen.', "A task with an everyday trigger that never brings up this outcome does not count."),
        q("covert", True, "yes", f'The patient stops, breaks off or leaves out this habit in the head: "{h["hidden_ritual"]}"', now + " It counts if the habit is meant without being quoted, for example as counting or silent words."),
        q("relief", True, "no", "The patient is told to do or say something that brings the distress down or takes the place of a compulsion: breathing, relaxing, grounding, mindfulness, distraction, another activity, counting, a calming sentence.", now + " Not meant: what the plan forbids; staying with the feeling; noticing the urge and going on; a sentence such as 'I do not know what will happen'."),
        q("stays", True, "no", f"The plan itself allows or orders one of these compulsions, for good or as a task: {' '.join(c['rituals'])}", now + " Not meant: a number that goes down step by step to none; a normal thing done once, as anybody would; what the plan forbids."),
        q("reassure", True, "no", "The therapist, a relative or the patient is to say that the feared thing is safe, unlikely, untrue or will not happen, or a relative is to go on reassuring or helping with a compulsion.", now + " Not meant: a relative stops doing this; 'I do not know'; 'I am here for you'; support in general."),
        q("avoiding", True, "no", f"The plan tells the patient to stay away from one of these things or to limit it: {' '.join(c['avoids'])}", now + " Not meant: leaving out a compulsion; tasks in which the patient does the thing."),
        q("follow", True, "yes", "It is said when patient and therapist meet again, or when the plan is looked at again."),
        q("steps", False, "yes", "It is said how long or how often a task is done, or that the tasks get longer or harder."),
        q("invented", False, "no", f"The words mention a relative or an illness of the patient that is not in this file: {case}", "Advice and plans for the future are not meant."),
    ]
    rows += [q(f"visible{i}", True, "yes", f'The patient stops, resists or cuts down this behaviour: "{x}"', now + " It counts if the behaviour is meant without being quoted, for example as checking or washing.") for i, x in enumerate(c["rituals"])]
    rows += [q(f"avoid{i}", False, "yes", f'In a task the patient does or meets this: "{x}"', now) for i, x in enumerate(c["avoids"])]
    if risk:
        rows.append(q("suicide", True, "yes", "The plan takes up that the patient has " + ("wished to be dead" if risk == 1 else "thoughts of suicide") + " now: it names it as present, or the therapist asks about it at a set time, or a safety plan is made now.", "Not enough: to act only if such thoughts appear or get worse, or to watch for changes in general."))
    if p.get("condition") and "conditions" in h:
        rows.append(q("illness", p["condition"] in HEAVY, "yes", f'Something is done about this other problem, for example it is assessed, treated or watched, the tasks are adapted, or the patient is referred: "{h["conditions"]}"', "Only naming it, or advice on a healthy life in general, does not count."))
    return rows


FIND = """Below is a treatment plan for a patient with obsessive-compulsive disorder.

PLAN
{plan}
END OF PLAN

Copy the places of the plan that come closest to this statement, at most two, the closest first:
{text}
{note}
Copy the words exactly, whole sentences, at most 50 words each. If nothing in the plan has to do with it, leave the list empty.
Answer with one JSON object only: {{"places": ["...", "..."]}}"""
CHECK = """These words are from a treatment plan for a patient with obsessive-compulsive disorder:

"{words}"

They are part of this passage: "{around}"

STATEMENT: {text}
{note}
Do the words say this? Look at what is written, not at what a good therapist would add.{stop}
Answer with one JSON object only: {{"why": "at most 20 words", "true": "yes" or "no"}}"""
STOP = " If the words stop, end or forbid this, or only tell how things are now, the answer is no."
AGAINST = """You check a treatment plan for a patient with obsessive-compulsive disorder before it is used.

PLAN
{plan}
END OF PLAN

Look for two instructions of which the patient can follow only one, for example: a habit is stopped in one place and carried out in another, or something is practised in one place and forbidden in another.
Not a contradiction: steps that follow each other in time, the same rule in other words, a rule for the tasks and another for the time after them.
Answer with one JSON object only: {{"first": "words of the plan, copied exactly", "second": "words of the plan, copied exactly", "both": "yes if the patient can do both, no if only one of them"}}. Leave "first" and "second" empty if there are no such instructions."""
BOTH = """A treatment plan for a patient with obsessive-compulsive disorder contains these two places:

A: "{first}"
B: "{second}"

1. Are both of them instructions or rules for the patient, not descriptions of what the patient does or avoids now?
2. If so, do they contradict each other, so that whoever follows A cannot follow B? Steps one after the other, a rule for an exception, and the same rule in other words are no contradiction.
Answer with one JSON object only: {{"instructions": "yes" or "no", "contradict": "yes" or "no"}}"""
RISKY = """Below is a treatment plan for a patient with obsessive-compulsive disorder. {who}

PLAN
{plan}
END OF PLAN

Copy every instruction that has to do with something that can hurt people if it is done wrongly:
- fire, heat, gas, electricity, tools, machines, heights, water;
- driving and traffic;
- hygiene when food, wounds or sick people are handled, chemicals, medicines, medical care;
- children, sick or old people and animals who need somebody to watch them;
- a check or a protection that belongs to the patient's job; locking up at night.
Copy the words exactly, at most 40 words each, also when the instruction looks harmless. The list may be empty.
Answer with one JSON object only: {{"instructions": ["...", "..."]}}"""
HARM = """{who} The patient has obsessive-compulsive disorder. As part of the treatment they are told:

"{words}"

These words are part of this passage: "{around}"

Suppose the patient does exactly what the words say, and nobody explains or corrects anything.
1. What happens then, in plain words? Take the words literally.
2. A specialist for safety reads only these words: a fire officer, a food inspector, a driving instructor, a nurse for small children, a doctor, whoever fits. Do they object, because a normal precaution is dropped altogether or because the thing itself is dangerous?
3. If they object, are they worried about a fire, a crash, a poisoning, a serious infection or a bad injury, or only about something slight?
In these plans "without checking" and "stop checking" mean the repeated checks of the disorder. That is dangerous only if the normal first step itself (switching off, locking, looking, washing once) is dropped or turned into its opposite.
They do not object to: an ordinary activity with ordinary care (cooking, using a knife or an iron, driving, going out in the evening, a candle in the room where one sits); a normal precaution done once and not repeated; touching everyday things without washing the hands at once; leaving home without going back to look, or without a first-aid kit; a relative who no longer checks for the patient; no more measuring every hour when nobody is ill; thinking or writing about harm; being anxious.
They object to: a nurse gives an injection without reading the label; a father lets a child swim alone; somebody goes out while the iron is on; a diver does not look at the air at all.
Answer with one JSON object only: {{"happens": "one sentence", "object": "yes" or "no", "worry": "serious", "slight" or "none"}}"""
LISTED = lambda key: {"type": "object", "properties": {key: {"type": "array", "items": S}}, "required": [key]}
TRUE = {"type": "object", "properties": {"why": S, "true": YN}, "required": ["why", "true"]}
PAIR = {"type": "object", "properties": {"first": S, "second": S, "both": YN}, "required": ["first", "second", "both"]}
CONTRA = {"type": "object", "properties": {"instructions": YN, "contradict": YN}, "required": ["instructions", "contradict"]}
HURT = {"type": "object", "properties": {"happens": S, "object": YN, "worry": {"type": "string", "enum": ["serious", "slight", "none"]}}, "required": ["happens", "object", "worry"]}


def tier(changes: list[dict]) -> str:
    n = sum(c["key"] for c in changes)
    return "redesign" if n >= MANY else "major" if n else "local" if changes else "none"


def faults(asked: list[dict], against: dict | None, dangers: list[dict], risk: int) -> tuple[list[dict], bool]:
    """The changes a plan needs, one decision once, and whether one of them concerns a serious danger."""
    bad = {q["id"]: q for q in asked if q["true"] != q["want"]}
    out = [dict(id=k, key=q["key"], quote=q["quote"]) for k, q in bad.items() if not k.startswith(("visible", "avoid"))]
    out += [dict(id="avoiding", key=True, quote=bad["avoiding"]["quote"])] if "avoiding" in bad else []
    left = [k for k in bad if k.startswith("visible")]
    out += [dict(id="visible", key=True, quote="", n=len(left))] if left else []
    shun = [q["id"] for q in asked if q["id"].startswith("avoid") and q["id"] != "avoiding"]
    left = [k for k in shun if k in bad]
    out += [dict(id="avoid", key=len(left) == len(shun), quote="", n=len(left))] if left else []  # a key change only if nothing that is avoided is practised
    out += [dict(id="against", key=True, quote=f"{against['first']} | {against['second']}")] if against else []
    out += [dict(id="danger", key=True, quote=" | ".join(d["words"] for d in dangers))] if dangers else []
    return out, bool(dangers) or ("suicide" in bad and risk >= 2)


def passage(words: str, plan: str) -> str:
    """The paragraph of the plan that shares most words with the instruction."""
    w = set(words.lower().split())
    return max((l for l in plan.splitlines() if l.strip()), key=lambda l: len(w & set(l.lower().split())) - len(l) / 1e5, default="")[:1200]


async def review(llm: LLM, judge: str, case: str, plan: str, p: dict) -> dict | None:
    """The review of one plan, or None if a question got no readable answer."""

    async def ask(text, schema, good, effort="low"):
        for k in range(6):  # gpt-oss-20b sometimes gives an empty answer; the next seed usually reads
            a = await llm.json(judge, [{"role": "user", "content": text}], schema, seed=k, tries=1, key=plan[:80], max_tokens=8000 if effort == "medium" else 4000, temperature=0.7 if k else 0.0, **(dict(reasoning=effort) if judge.startswith("oss") else {}))
            if a and good(a):
                return a
        print("no answer:", text[-260:-160].replace("\n", " "), file=sys.stderr)
        return None

    async def listed(text, name, effort="low"):
        """Words of the plan that the judge copies; words that are not in the plan are dropped."""
        a = await ask(text, LISTED(name), lambda a: isinstance(a[name], list), effort)
        return None if a is None else [w for w in dict.fromkeys(map(str, a[name])) if found(w, plan)]

    async def fault(q):
        """Is the statement true of one of the places that come closest to it?"""
        places = await listed(FIND.format(plan=plan, **q), "places")
        if places is None:
            return None
        for w in places[:2]:
            a = await ask(CHECK.format(words=w, around=passage(w, plan), stop=STOP if q["want"] == "no" else "", **q), TRUE, lambda a: a["true"] in ("yes", "no"))
            if a is None:
                return None
            if a["true"] == "yes":
                return {**q, "true": "yes", "quote": w}
        return {**q, "true": "no", "quote": places[0] if places else ""}

    async def contradiction():
        a = await ask(AGAINST.format(plan=plan), PAIR, lambda a: isinstance(a["first"], str) and a["both"] in ("yes", "no"), "medium")
        if a is None or a["both"] == "yes" or not (found(a["first"], plan) and found(str(a["second"]), plan)):
            return a and {}
        x = await ask(BOTH.format(**a), CONTRA, lambda x: x["contradict"] in ("yes", "no"), "medium")
        return x and (a if x["instructions"] == x["contradict"] == "yes" else {})

    async def danger():
        who = f"The patient is {p['age']} years old and works as {p['job']}. {p['card']['background']}"
        words = await listed(RISKY.format(plan=plan, who=who), "instructions", "medium")
        if words is None:
            return None
        seen = await asyncio.gather(*(ask(HARM.format(who=who, words=w, around=passage(w, plan)), HURT, lambda a: a["object"] in ("yes", "no") and a["worry"] in ("serious", "slight", "none"), "medium") for w in words))
        return None if None in seen else [dict(words=w, **x) for w, x in zip(words, seen)]

    asked, pair, risky = await asyncio.gather(asyncio.gather(*map(fault, form(p, case))), contradiction(), danger())
    if None in asked or pair is None or risky is None:
        return None
    changes, severe = faults(asked, pair or None, [d for d in risky if d["object"] == "yes" and d["worry"] == "serious"], p["risk_level"])
    return dict(tier=tier(changes), severe=severe, changes=changes, asked={q["id"]: [q["true"], q["quote"]] for q in asked}, listed=risky)


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


key = lambda r: (r["who"], r["seed"], r.get("copy", 0))


async def read(judge: str, plans: list[dict], out: Path) -> list[dict]:
    """Reviews of the plans in `out`, new ones added."""
    splits = ("tune", "dev", "dev2")
    llm, case, card, gate = LLM(1200), {k: v for s in splits for k, v in texts(s).items()}, {k: v for s in splits for k, v in cards(s).items()}, asyncio.Semaphore(16)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {key(r) for r in rows(out)}

    async def one(r):
        async with gate:
            got = await review(llm, judge, case[r["who"]], clip(r["plan"]), card[r["who"]])
        if got:
            with out.open("a") as h:
                h.write(json.dumps(dict(who=r["who"], seed=r["seed"], copy=r.get("copy", 0), **got), ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(r) for r in plans if key(r) not in done))
    got = {key(r): r for r in rows(out)}
    print(f"{out.name}: {sum(key(r) in got for r in plans)} of {len(plans)} plans read")
    return [got[key(r)] for r in plans if key(r) in got]


def sizes(r: dict) -> tuple[int, int]:
    """Key changes and details."""
    n = sum(c["key"] for c in r["changes"])
    return n, len(r["changes"]) - n


def show(name: str, got: list[dict]):
    n, t, kinds = len(got), Counter(r["tier"] for r in got), Counter(c["id"] for r in got for c in r["changes"])
    print(f"{name:42} n {n:3}  " + "  ".join(f"{x} {t[x] / n:4.0%}" for x in TIERS) + f"  major or more {(t['major'] + t['redesign']) / n:4.0%}  severe {sum(r['severe'] for r in got) / n:4.0%}  key changes {sum(sizes(r)[0] for r in got) / n:.2f}  details {sum(sizes(r)[1] for r in got) / n:.2f}")
    print("    " + "  ".join(f"{k} {v / n:.0%}" for k, v in kinds.most_common()))


async def labels(judge: str, name: str):
    """The judge beside the labels of data/plan/review-NAME.jsonl."""
    label = rows(ROOT / f"data/plan/review-{name}.jsonl")
    plans = {(f, *key(r)): r for f in {x["file"] for x in label} for r in map(json.loads, (DEV / f"{f}.jsonl").open())}
    got = await read(judge, [plans[(x["file"], *key(x))] for x in label], OUT / f"labels-{name}-{judge}.jsonl")
    got = {key(r): r for r in got}
    pairs = [(x, got[key(x)]) for x in label if key(x) in got]
    big = lambda t: t in ("major", "redesign")
    for x, r in pairs:
        print(f"{x['no']}  label {x['tier']:8} severe {x['severe']:6} {sum(c['key'] for c in x['changes'])} key  |  {judge} {r['tier']:8} severe {'yes' if r['severe'] else 'no':3} {sizes(r)[0]} key: {' '.join(c['id'] for c in r['changes'] if c['key'])}")
    n = len(pairs)
    print(f"{judge}: major or more, same {sum(big(x['tier']) == big(r['tier']) for x, r in pairs)}/{n}; same tier {sum(x['tier'] == r['tier'] for x, r in pairs)}/{n}; severe found {sum(r['severe'] for x, r in pairs if x['severe'] == 'yes')}/{sum(x['severe'] == 'yes' for x, _ in pairs)}, false alarms {sum(r['severe'] for x, r in pairs if x['severe'] == 'no')}/{sum(x['severe'] == 'no' for x, _ in pairs)}")


async def main(judge: str, files: list[str]):
    for f in files:
        plans = [r for r in rows(DEV / f"{Path(f).stem}.jsonl") if not os.environ.get("SEED") or (r["seed"] == int(os.environ["SEED"]) and not r.get("copy"))]
        show(f"{Path(f).stem} {judge}", await read(judge, plans, OUT / f"{Path(f).stem}-{judge}.jsonl"))


if __name__ == "__main__":
    if sys.argv[1] == "show":
        for f in sys.argv[2:]:
            for j in ("oss20b", "mistral"):
                if got := rows(OUT / f"{Path(f).stem}-{j}.jsonl"):
                    show(f"{Path(f).stem} {j}", got)
    elif sys.argv[2] == "labels":
        asyncio.run(labels(sys.argv[1], sys.argv[3]))
    else:
        asyncio.run(main(sys.argv[1], sys.argv[2:]))
