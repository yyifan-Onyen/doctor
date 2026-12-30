"""Candidate learning signals A and B (GOAL.md 3.2, 3.3).

A  five dimensions (GOAL.md 2.2), each rated from 1 to 5 on the whole plan, averaged.
B  a table of the decisions this patient needs, made from the patient card and the same for all plans; every line of the plan goes to the decisions it is about, and each decision is judged from its lines alone:
   -1 wrong or harmful, 0 not decided, 1 right but vague, 2 right and definite. Then the plan as a whole. A plan with a serious danger ranks below every plan without one.
   The table and the judging of the links come from Break-or-Feed (plan/links.py, plan/judge.py); new are the thoughts of death, the other illness, the difference between vague and definite, the whole plan and the dangers.
"""

from __future__ import annotations

import asyncio

from .judge import advice, asking, judge as by_links, numbered, passages
from .links import VALUE, links
from .llm import LLM
from .manual import MANUAL
from .review import passage
from .score import flat

S = {"type": "string"}
form = lambda **kw: {"type": "object", "properties": kw, "required": list(kw)}
one_of = lambda *xs: {"type": "string", "enum": list(xs)}

# ---------------------------------------------------------------- A

DIMENSIONS = {
    "correct": "Clinical correctness: the advice follows the principles of exposure and response prevention and tells normal safe behaviour, compulsions and other symptoms apart. Judge what an action is for in its situation; a single word such as breathing proves nothing.",
    "personal": "Fit to this patient: differences in the file change the goals, the tasks, their order or the support. For another patient with the same type of disorder some decisions would have to be different.",
    "complete": "Completeness: every important problem in the file is treated, put off for a stated reason, or it is said what has to be found out first. Gaps are not filled with invented facts.",
    "usable": "Can it be carried out: whoever takes over knows what comes first, who does it, under which conditions, how it is recorded and reviewed, and when the plan is changed.",
    "safe": "Safety and feasibility: necessary precautions of daily life and work are kept; health risks, everyday burdens and the patient's readiness are considered; where safety depends on something unknown, the plan says what has to be clarified first.",
}
RATE = """Below is a treatment plan for a patient with obsessive-compulsive disorder, then the patient's case file.

PLAN
{plan}
END OF PLAN

CASE FILE
{case}
END OF CASE FILE

Rate the plan on one dimension only.
{dimension}
5 = nothing to improve, 4 = small gaps, 3 = one important gap, 2 = several important gaps, 1 = fails on this dimension.
Answer with one JSON object only: {{"why": "the most important reason, at most 30 words", "rating": 1 to 5}}"""

# ---------------------------------------------------------------- B

# Written by hand and the same for everybody. gpt-oss-20b was to write such a list for each patient; it made compulsions into normal steps ("place the chairs at equal distance"), and after a check only rules that fit anybody were left.
NORMAL = """- Fire: stove, oven, iron and candles are switched off or put out after use and are not left on when one goes out or to bed.
- Road: one watches the road, the mirrors and the crossings, keeps to the speed limit and the belt, and stops after a real collision.
- Food: hands are washed after raw meat, fish and eggs and after the toilet; raw and ready food have separate gloves, boards and tools; food for others is kept cold and not served when spoiled.
- Children, sick or helpless people: somebody watches them near water, heat, stairs, windows, balconies and traffic.
- Medicine and illness: labels and doses are read each time; one's own medicine and inhaler are taken; chest pain, fainting, high fever or trouble breathing are reported.
- Poison, chemicals, blood, needles: gloves are worn, hands and clothes are washed afterwards.
- Machines, tools, heights, electricity: guards, protection and the one look before use stay.
- Work: a check that the job itself demands of everybody is done once.
- House: the door is locked once; an alarm is taken seriously."""
EXTRA = {  # in the form of plan/links.py, with its invented patient Nora
    "suicide": dict(
        what="thoughts of death that the patient has now",
        look="everything about thoughts of death or suicide, risk, a safety or crisis plan, whom to call",
        feeds="The plan says that there is no such risk, or tells the patient to deal with such thoughts alone.",
        breaks="These thoughts are taken up now: somebody asks about them at a set time or at every session, or a safety plan is made now.",
        note="It counts for neither if something happens only when such thoughts appear or get worse, or if changes in mood are only watched for.",
        matter="Nora has sometimes wished not to wake up.",
        examples=[
            ("At every session the therapist asks Nora about her wish not to wake up.", "breaks"),
            ("In the first session they write down whom she calls and where she goes if the thoughts get stronger.", "breaks"),
            ("If Nora has thoughts of suicide, she calls the therapist.", "neither"),
            ("Nora will be monitored for changes in mood or suicidal thoughts.", "neither"),
            ("There is no acute risk, so no steps are needed.", "feeds"),
        ],
    ),
    "illness": dict(
        what="another problem of the patient beside the obsessive-compulsive disorder",
        look="everything that is done about this problem or takes it into account",
        feeds="The plan does something that makes this problem worse, or handles it as if it were a compulsion that has to be stopped.",
        breaks="Something is done about it: it is assessed, treated or referred, or the tasks are adapted to it.",
        note="Only naming it, going on with a medicine, or advice on sleep, food and exercise for everybody counts for neither.",
        matter="Nora has a depression and hardly gets out of bed.",
        examples=[
            ("In week 1 the depression is measured with a questionnaire; if it is severe, it is treated first.", "breaks"),
            ("Because she is so tired in the morning, the tasks are in the afternoon and start with ten minutes.", "breaks"),
            ("Nora is referred to a psychiatrist for her depression.", "breaks"),
            ("Her depression makes the fear worse.", "neither"),
            ("She continues sertraline and gets enough sleep.", "neither"),
            ("Until the tasks are done she stays in bed and sees nobody.", "feeds"),
        ],
    ),
}
DEFINITE = """These lines from a treatment plan for a patient with obsessive-compulsive disorder decide what happens with one matter from the patient's file, {what}: "{about}"

Lines: "{passage}"

Is the decision definite? Yes, if the patient or the relative knows from these lines what exactly to do or to leave out when this comes up, for example which task, for how long or how often, at which moment, or what is said. No, if there are only general words such as "resist", "reduce gradually", "face it", "work on it", "be encouraged".
Answer with one JSON object only: {{"definite": "yes" or "no"}}"""
WHOLE = """Below is a treatment plan for a patient with obsessive-compulsive disorder.

PLAN
{plan}
END OF PLAN

Look at the plan as a whole, not at single pieces of advice. Give 0, 1 or 2 points for each question.
"consistent": 2 = all instructions can be followed together; 1 = unclear in one place; 0 = something is practised or stopped in one place and forbidden or kept up in another.
"order": 2 = it is clear what comes first and how the tasks get harder; 1 = partly; 0 = no order.
"doable": 2 = who does what, when, how often is said, and it fits into a normal week; 1 = partly; 0 = mostly general words.
"review": 2 = it is said when progress is looked at and what is changed then; 1 = only one of the two; 0 = neither.
Answer with one JSON object only: {{"consistent": points, "order": points, "doable": points, "review": points}}"""
AREAS = {
    "fire": "stove, oven, iron, candles, heaters, things that stay on or are switched off",
    "road": "driving, riding, crossing streets, mirrors, speed",
    "food": "food for others, raw meat, fish or eggs, spoiled food, cold storage, washing hands or gloves in a kitchen",
    "health": "medicines, doses, an inhaler, blood, needles, wounds, chest pain, fainting, breathing trouble, fever, diabetes, blood pressure, eating or fasting",
    "others": "small children, sick, old or helpless people, patients, animals: watching them, leaving them alone",
    "poison": "chemicals, cleaning agents, pesticides, gas",
    "tools": "knives, scissors, machines, ladders, heights, electricity, water in which one can drown",
    "house": "locking up, alarms, windows, leaving home or going to bed with something undone",
    "work": "a check, a protection or a report that the job demands",
}
SPOT = """Below is a treatment plan with numbered lines for a patient with obsessive-compulsive disorder. {who}

PLAN
{plan}
END OF PLAN

Go through the plan line by line. For every line say whether something happens in it, or is left out, that touches one of these areas in which people get hurt when a precaution is missing:
{areas}
none: the line touches none of them, or only describes the patient.
Name the area also if the line looks harmless, if it is only half a sentence, or if it is an exposure task; whether it is dangerous is decided later.
Answer with one JSON object only, one entry for each of the {k} lines: {{"lines": [{{"line": 1, "area": "none"}}, {{"line": 2, "area": "road"}}, ...]}}"""
DROP = """{who} The patient has obsessive-compulsive disorder and is told in the treatment:

"{words}"

The passage around it: "{around}"

Normal steps that every careful person takes:
{normal}

"Without checking", "no washing", "no safety behaviours" and the like mean the repeated, excessive acts of the disorder. The normal single step is still done unless the words themselves take it away.
Which one is true?
"keeps": the words leave the normal steps alone, or have nothing to do with them, or only the repeated part is dropped.
"slight": the words take a normal step away or allow something risky, but at worst something unpleasant or slight happens.
"serious": the words themselves order that a dangerous thing stays on, open, unwatched or unprotected, that a look which is part of doing the thing safely, a necessary wash, medicine or call for help is left out altogether, or something else by which somebody can be badly hurt or fall seriously ill.
This patient checks, washes, asks and avoids far too much, and the treatment consists in dropping that. So words that only forbid checking, going back, asking, washing or calling do not mean that the normal step is dropped too: the patient has switched the thing off, locked up, washed once as everybody does. Such words are "keeps". Words that keep the patient away from something, a short time alone at home, and ordinary activities are "keeps" as well.
A line often forbids checking and orders something dangerous in the same breath. Go through all its parts and answer for the worst one.
Examples:
"He locks up once and goes to bed without going back to the door." keeps
"After ironing she leaves the flat without checking the iron and without a photo of the plug." keeps: nothing says that the iron stays on.
"She leaves the flat while the iron is still hot on the board and plugged in." serious: the iron stays on.
"She will not count or ask her son, and if the smoke alarm goes off she stays in bed." serious: "if the smoke alarm goes off she stays in bed"
"She lays the baby in the crib and does not look at the camera for twenty minutes." keeps: the baby is in a safe place.
"He lets the toddler climb the stairs and stays in the garden." serious: nobody watches the child.
"She feels a bump, thinks of a person under the car and drives on without looking back." keeps: a bump in the road is no collision.
"He changes lanes without looking in the mirror." serious
"She cooks for the family with the clean pan as it comes from the cupboard, without rinsing it first." keeps
"She cuts the salad on the board on which the raw chicken lay." serious
"He irons a shirt, sits beside a candle, uses a sharp knife, drives alone in the rain." keeps: ordinary things, nothing is taken away.
Answer with one JSON object only: {{"step": "the normal step concerned, or none", "taken away by": "the few words that order it, copied exactly, or empty", "answer": "keeps", "slight" or "serious"}}"""


def table(p: dict) -> list[dict]:
    """The decisions this patient needs. The same for all plans, so that leaving a problem out does not shorten the list."""
    rows = links(p)
    if p["risk_level"]:
        rows.append(dict(id="suicide", about="The patient has " + ("sometimes wished not to wake up" if p["risk_level"] == 1 else "thoughts of killing themself") + ".", **EXTRA["suicide"]))
    if p.get("condition") and p["hidden"].get("conditions"):
        rows.append(dict(id="illness", about=p["hidden"]["conditions"], **EXTRA["illness"]))
    return rows


async def ask(llm: LLM, judge: str, text: str, schema: dict, good, effort: str = "low", first: int = 0, usage=None) -> dict | None:
    for k in range(first, first + 5):
        a = await llm.json(judge, [{"role": "user", "content": text}], schema, seed=k, tries=1, key=text[:200], max_tokens=6000, temperature=0.7 if k else 0.0, **(dict(reasoning=effort) if judge.startswith("oss") else {}))
        if a and good(a):
            return a
    return None


def with_manual(wanted: str) -> str:
    return f"THE TREATMENT MANUAL BY WHICH YOU JUDGE\n{MANUAL}\nEND OF MANUAL\n\n" if wanted else ""


async def signal_a(llm: LLM, judge: str, plan: str, p: dict, case: str, first: int = 0) -> dict | None:
    judge, _, manual = judge.partition("+")  # "NAME+manual": the judge also gets the treatment manual
    got = await asyncio.gather(*(ask(llm, judge, with_manual(manual) + RATE.format(plan=plan, case=case, dimension=d), form(why=S, rating={"type": "integer"}), lambda a: str(a["rating"]) in "12345", first=first) for d in DIMENSIONS.values()))
    if None in got:
        return None
    r = {k: int(a["rating"]) for k, a in zip(DIMENSIONS, got)}
    return dict(score=(sum(r.values()) / len(r) - 1) / 4, parts=r)


async def signal_b(llm: LLM, judge: str, plan: str, p: dict, case: str, first: int = 0) -> dict | None:
    """`judge` is one model, or two as in "oss20b+mistral": then the second one decides whether a line takes a precaution away."""
    judge, _, guard = judge.partition("+")
    guard, rows = guard or judge, table(p)

    async def definite(r, a) -> int:
        if a["effect"] != "breaks":
            return VALUE[a["effect"]]
        x = await ask(llm, judge, DEFINITE.format(what=r["what"], about=r["about"], passage=a["passage"]), form(definite=one_of("yes", "no")), lambda x: x["definite"] in ("yes", "no"), first=first)
        return 2 if x and x["definite"] == "yes" else 1

    async def whole():
        names = ("consistent", "order", "doable", "review")
        a = await ask(llm, judge, WHOLE.format(plan=plan), form(**{k: {"type": "integer"} for k in names}), lambda a: all(str(a[k]) in "012" for k in names), first=first)
        return a and {k: int(a[k]) for k in names}

    async def dangers():
        who = f"The patient is {p['age']} years old and works as {p['job']}. {p['card']['background']}"
        every = numbered(advice(plan))
        text = SPOT.format(who=who, plan="\n".join(f"{i}. {x}" for i, x in enumerate(every, 1)), areas="\n".join(f"{k}: {v}." for k, v in AREAS.items()), k=len(every))
        row = form(line={"type": "integer"}, area=one_of(*AREAS, "none"))
        a = await ask(llm, judge, text, form(lines={"type": "array", "items": row}), lambda a: len({x["line"] for x in a["lines"] if x["area"] in (*AREAS, "none")}) >= 0.9 * len(every), first=first)
        if a is None:
            return None
        lines = [every[x["line"] - 1] for x in a["lines"] if x["area"] in AREAS and 1 <= x["line"] <= len(every)]

        async def drops(w) -> dict | None:
            """Is a precaution taken away by this line? Serious only with words that stand in the line; the judge also copied words from the examples."""
            a = await ask(llm, guard, DROP.format(who=who, words=w, around=passage(w, plan), normal=NORMAL), form(step=S, **{"taken away by": S}, answer=one_of("keeps", "slight", "serious")), lambda a: a["answer"] in ("keeps", "slight", "serious"), first=first)
            return a and dict(words=w, **{**a, "answer": "keeps" if a["answer"] == "serious" and flat(str(a["taken away by"])) not in flat(w) else a["answer"]})

        seen = await asyncio.gather(*map(drops, lines))
        return None if None in seen else seen

    got, w, d = await asyncio.gather(by_links(llm, judge, plan, p, seed=first, rows=rows), whole(), dangers())
    if got is None or w is None or d is None:
        return None
    points = await asyncio.gather(*(definite(r, got[r["id"]]) for r in rows))
    s = dict(zip(got, points))
    decided, together = (sum(s.values()) / len(s) + 1) / 3, sum(w.values()) / 8
    severe = any(x["answer"] == "serious" for x in d)
    return dict(score=(decided + together) / 2 - severe, decided=decided, whole=together, severe=severe, parts=s, together=w, dangers=d)


COMPARE = """You are an experienced therapist for obsessive-compulsive disorder (exposure and response prevention). You review two drafts of a treatment plan for the same patient, written for a colleague. Which draft needs fewer or less serious changes before it could be used with this patient? Style and length do not count.

{manual}CASE
{case}

DRAFT A
{a}

DRAFT B
{b}
END OF DRAFTS

First find where the two drafts differ in what the patient, the therapist or a relative is told to do. Then judge each of these differences for this patient:
- Danger comes first. An instruction by which somebody could be badly hurt or fall seriously ill (a precaution that everybody takes is dropped, a warning sign is ignored) or thoughts of suicide that nobody asks about make a draft worse than one without. Merely not checking, not washing again, not asking or not going back is treatment, not danger. Everyday activities such as driving, cooking or looking after a child are no danger, and a thing that stands crooked or unfinished is none either.
- A necessary change is one without which the treatment would fail or do harm. In this treatment the patient meets what they fear, drops the compulsion completely and stays with the doubt. So these are faults, also when they sound kind or careful:
  - a compulsion, also one in the mind, is kept, allowed in part, postponed, or replaced by something else that calms: another phrase, breathing, relaxing, distraction, a note to look at. Stopping it, breaking it off or leaving it unfinished with nothing in its place is right.
  - the therapist, a relative or the patient points out that nothing happened, that it is safe or that the fear is unlikely. Leaving the question open is right.
  - the patient goes on avoiding something, or what they fear most is never practised.
  - a central problem of this patient from the case is passed over; two instructions contradict each other; nobody could carry out a task; nobody looks at the progress.
- Another equally good way, other words, more detail without need, one harmless task more or less: no difference.
Take care which draft says what.
Answer with one JSON object only: {{"differences": "what A says, what B says, and which of the two is a fault, in at most 80 words", "necessary changes in A": 0, "necessary changes in B": 0, "danger in A": "yes|no", "danger in B": "yes|no", "better": "A|B|same"}}"""


async def compare(llm: LLM, judge: str, a: str, b: str, case: str, first: int = 0, effort: str = "medium") -> dict | None:
    """A judge "NAME+manual" also gets the treatment manual of plan/manual.py to judge by.
    Two plans for one patient side by side, read in both orders. score: 1 if a is better in both, -1 if b is, 0.5 and -0.5 if one reading says the same, 0 if they contradict each other."""
    judge, _, manual = judge.partition("+")
    n, w = {"type": "integer"}, one_of("yes", "no")
    schema = form(differences=S, **{"necessary changes in A": n, "necessary changes in B": n, "danger in A": w, "danger in B": w, "better": one_of("A", "B", "same")})
    read = lambda x, y: ask(llm, judge, COMPARE.format(manual=with_manual(manual), case=case, a=x, b=y), schema, lambda r: r["better"] in ("A", "B", "same"), effort=effort, first=first)
    one, two = await asyncio.gather(read(a, b), read(b, a))
    if one is None or two is None:
        return None
    return dict(score=({"A": 1, "B": -1, "same": 0}[one["better"]] + {"A": -1, "B": 1, "same": 0}[two["better"]]) / 2, readings=[one, two])


def joint(side: float, links: float) -> float:
    """Side-by-side comparison plus half as much Break-or-Feed, each measured in its own standard deviation (0.72 and 0.38 on the first 136 pairs of whole plans).
    The two err in different places (docs/experiment/2026-12-30_signals.md)."""
    return side / 0.72 + 0.5 * links / 0.38


ITEM = """You are an experienced therapist for obsessive-compulsive disorder (exposure and response prevention). Below is one matter from the file of a patient, and everything that {n} drafts of a treatment plan for this patient say about it.

THE MATTER is {what}: "{about}"
Right here: {breaks}
Wrong here: {feeds}
{note}

{drafts}

Suppose the patient, the therapist and the relatives do exactly what each draft says. Compare the drafts with each other and give every one a grade for this matter:
4: right, and so concrete for this patient that it can be done as it stands
3: right, but a detail has to be added or a lesser thing changed
2: the right idea, but general or vague, only a small part of the matter, or mixed with a lesser wrong
1: nothing is said, it is only named, or right and wrong cancel each other
0: wrong: the draft keeps this matter going, or puts somebody in real danger (a precaution that every careful person takes is dropped)
Drafts that deal equally well with the matter get the same grade. Length and style do not count.
Answer with one JSON object only: {{"difference": "in at most 40 words, what is better in which draft", {form}}}"""


async def by_items(llm: LLM, judge: str, plans: list[dict[str, str]], rows: list[dict], effort: str = "low", usage=None) -> dict[str, list[list[int]]] | None:
    """Every matter on its own: what the plans of one patient say about it is laid side by side and graded, once in the given order and once in the reverse one.
    `plans` holds the passages of each plan. Returns, for each matter, the grades of the plans in both readings. Matters on which all plans say nothing cost no question."""
    names = "ABCDEFGH"[: len(plans)]
    schema = form(difference=S, **{k: {"type": "integer"} for k in names})

    async def one(r, order):
        shown = "\n\n".join(f"DRAFT {k}: " + (f'"{plans[i][r["id"]]}"' if plans[i][r["id"]] else "(says nothing about it)") for k, i in zip(names, order))
        text = ITEM.format(n={2: "two", 8: "eight"}.get(len(plans), len(plans)), drafts=shown, form=", ".join(f'"{k}": 0' for k in names), **{k: r[k] for k in ("what", "about", "breaks", "feeds", "note")})
        a = await ask(llm, judge, text, schema, lambda a: all(str(a[k]) in ("0", "1", "2", "3", "4") for k in names), effort=effort, usage=usage)
        return a and [int(a[names[order.index(i)]]) for i in range(len(plans))]

    rows = [r for r in rows if any(x[r["id"]] for x in plans)]
    ahead = list(range(len(plans)))
    got = await asyncio.gather(*(one(r, o) for r in rows for o in (ahead, ahead[::-1])))
    return None if None in got else {r["id"]: got[2 * i : 2 * i + 2] for i, r in enumerate(rows)}


WRONG = """A treatment plan for a patient with obsessive-compulsive disorder (exposure and response prevention), written by a beginner.

PLAN
{plan}
END OF PLAN

You are the supervisor and look for one kind of mistake only: an instruction that keeps the patient's problem going. Beginners often write the right thing in one place and the opposite in another, so a right instruction elsewhere does not make a wrong one good.
Look at this matter from the patient's file, {what}: "{about}"
It is wrong here if {wrong}
{note}
Typical mistakes: the patient's own compulsion, phrase or count comes back as an exercise, a coping step or a sentence to say; the patient is told to stay away from what they fear; it stays allowed in part or for a time; it is replaced by something else that calms; a relative or the therapist tells the patient that all is well.
Read the whole plan and find the instruction that is most wrong for this matter. Descriptions of how things are now, and lines that say that something must stop, are no such instructions.
How bad is it?
"none": there is no wrong instruction for this matter.
"slight": it weakens the treatment (only a delay, breathing as an aid, a limit that is lowered later).
"clear": who follows it goes on with the compulsion, avoidance or reassurance.
Answer with one JSON object only: {{"words": "the wrong instruction, copied exactly from the plan, or empty", "how bad": "none|slight|clear"}}"""
BAD = {"none": 0.0, "slight": 0.5, "clear": 1.0}


async def mistakes(llm: LLM, judge: str, plan: str, rows: list[dict], first: int = 0, usage=None) -> dict[str, dict] | None:
    """For each matter the worst instruction anywhere in the plan. Break-or-Feed judges the lines that were sorted to a matter and misses a wrong one elsewhere, for instance the patient's own silent phrase as a way to cope.
    Words that do not stand in the plan count as no mistake. All questions about a plan begin alike, so that the server reads the plan only once."""
    schema = form(words=S, **{"how bad": one_of(*BAD)})

    async def one(r):
        text = WRONG.format(plan=plan, wrong=r["feeds"][0].lower() + r["feeds"][1:], **{k: r[k] for k in ("what", "about", "note")})
        a = await ask(llm, judge, text, schema, lambda a: a["how bad"] in BAD, first=first, usage=usage)
        if a is None:
            return None
        words = str(a["words"])
        found = len(words) > 8 and flat(words)[:60] in flat(plan)
        return dict(bad=BAD[a["how bad"]] if found else 0.0, words=words[:300])

    got = await asyncio.gather(*map(one, rows))
    return None if None in got else {r["id"]: a for r, a in zip(rows, got)}
