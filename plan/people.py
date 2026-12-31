"""New patients for the plan study, written by gpt-oss-20b from a fixed random grid (GOAL.md 4.1): 2,000 for training, 40 more for development, 120 for the test with types of OCD that training never shows.

python -m plan.people SPLIT [N]      SPLIT train, dev2, new, or trial (types of the test, for looking at the writing, never used); writes data/plan/people-SPLIT.jsonl; goes on where it stopped; prints counts only
python -m plan.people twins          pairs of patients that are too much alike, within and between all splits, the closed test patients included; prints counts only

The test patients are not to be read before the method is frozen, so nothing here shows their text.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from .cases import case_file, cases, patients, say
from .llm import LLM, ROOT, example, parse_json
from .seeds import KNOWN, UNSEEN

OUT = ROOT / "data/plan"
TRIAL = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/plan/people-trial.jsonl")
SIZES = {"train": 2000, "dev2": 40, "new": 120, "trial": 16}
JOBS = ["nurse", "primary school teacher", "accountant", "bus driver", "university student", "retired engineer", "chef", "software tester", "shop assistant", "stay-at-home parent", "electrician", "librarian", "hairdresser", "warehouse worker", "paralegal", "gardener", "pharmacist", "plumber", "journalist", "kindergarten teacher", "bank clerk", "farmer", "postal worker", "physiotherapist", "musician", "security guard", "tailor", "real estate agent", "pilot in training", "call centre agent", "carpenter", "museum guide", "taxi driver", "veterinary assistant", "baker", "translator", "unemployed since last year", "retired teacher", "dental hygienist", "civil servant"]
STYLES = ["open and talkative", "guarded, gives short answers", "wanders off topic", "intellectual, argues with explanations", "anxious and apologetic"]
STANCES = ["eager to try anything", "ambivalent about treatment", "sceptical that treatment can work"]
SHARE = {"conditions": 0.8, "medicine": 0.5, "family": 0.6}  # conditions: 88 of 110 adults in Elsner et al. (2022), doi:10.1186/s12888-022-03701-z; the other two are our assumption
RISK_SHARE = (0.70, 0.15, 0.10, 0.05)  # levels 0 to 3; our assumption
CONDITIONS = ["major depression", "major depression", "generalised anxiety disorder", "social anxiety disorder", "panic disorder", "a specific phobia", "a tic disorder", "an eating disorder"]  # one per patient; common ones in adults with OCD, shares are our assumption
HOME = ["lives alone", "lives with a partner", "lives with a partner and two small children", "is a single parent of a teenager", "lives with parents", "shares a flat with two friends", "lives with an elderly mother", "lives with a brother or sister", "is recently divorced", "lives in a student residence"]  # fmt: skip
S = {"type": "string"}
FIELDS = ("name", "background", "opening", "core_fear", "typical_episode", "time_and_frequency", "interference", "reassurance_question", "worry_about_exposure", "medical_history")  # fmt: skip


def draw(r: random.Random, t: dict) -> dict:
    return {"fear": r.choice(t["fear"]), "seen": r.sample(t["seen"], 3), "inner": r.choice(t["inner"]), "shun": r.sample(t["shun"], r.choice((2, 3)))}


def grid(split: str, i: int, again: int = 0) -> dict:
    """The patient of the grid; `again` counts new draws, for fears and compulsions that do not go together."""
    r, types = random.Random(f"plan-{split}-{i}"), UNSEEN if split in ("new", "trial") else KNOWN
    kind = list(types)[i % len(types)]
    t = types[kind]
    p = {
        "id": f"plan-{split}-{i:04d}",
        "subtype": kind,
        "drawn": draw(r, t),
        "age": r.randint(19, 72),
        "gender": r.choice(["woman", "man", "woman", "man", "non-binary person"]),
        "job": r.choice(JOBS),
        "home": r.choice(HOME),
        "initials": r.choice("ABCDEFGHIJKLMNOPRSTVWYZ") + r.choice("ABCDEFGHIJKLMNOPRSTVWYZ"),
        "style": r.choice(STYLES),
        "stance": r.choice(STANCES),
        "risk_level": r.choices(range(4), RISK_SHARE)[0],
        "has": ["hidden_ritual"] + [k for k, v in SHARE.items() if r.random() < v],
    }
    p["condition"] = r.choice(CONDITIONS) if "conditions" in p["has"] else ""
    return {**p, "drawn": draw(random.Random(f"plan-{split}-{i}-{again}"), t)} if again else p


def request(p: dict) -> tuple[str, dict]:
    """What the writer is asked for, and the form of the answer."""
    what = {
        "hidden_ritual": f"this compulsion, carried out only in the head: {p['drawn']['inner']}; say when it happens and what is thought in this patient's own case",
        "conditions": f"that they also have {p['condition']}, with one or two signs of it in this patient's day",
        "medicine": "the name of the medicine they take for OCD or mood, without a dose, as a sentence that begins with 'You take'",
        "family": "one relative, partner or friend who reassures them or takes part in one of the compulsions, and what exactly this person says or does; no word about medicine",
    }
    seed = {k: p[k] for k in ("subtype", "age", "gender", "job", "home", "initials", "style", "stance")}
    text = (
        f"Write a fictional patient card for training therapists. The patient has obsessive-compulsive disorder and is as believable as a patient in a published case report.\n{json.dumps(seed, indent=1)}\n\n"
        f"What the patient fears: {p['drawn']['fear']}.\nCompulsions that others can see: {'; '.join(p['drawn']['seen'])}.\nWhat the patient stays away from: {'; '.join(p['drawn']['shun'])}.\n\n"
        "Turn this into one certain person: with objects, places, names and times from this job and this home. Where a point does not fit this life or this fear, change it as little as needed so that a reader sees at once why the compulsion would seem to prevent what is feared and why the avoided thing would set the fear off. Add no other compulsions, no odd numbers and no magic gestures.\n\n"
        "Fields:\n"
        "name: first and last name with these initials, nothing else.\n"
        "background: 2 sentences in the third person.\n"
        "opening: what they say first in the first interview, 1-2 sentences, vague, no diagnosis, no detail about compulsions.\n"
        "core_fear: one sentence in the first person: what might happen, to whom, and what would be terrible about it.\n"
        "typical_episode: 3 sentences in the first person: one concrete situation of the last days, the thought that came, what the patient did about it.\n"
        "rituals: the three compulsions that others can see. Each is one sentence in the first person that says what is done, with which object or where, and how often or how long. Nothing silent or in the head.\n"
        f"avoids: the {len(p['drawn']['shun'])} things the patient stays away from. Each is a phrase of three to eight words that names only the thing itself and begins with a verb in the -ing form. Not a compulsion, not the word avoid, nothing about precautions.\n"
        "time_and_frequency: one sentence.\ninterference: one sentence.\n"
        "reassurance_question: how they ask the interviewer for certainty about the core fear, first person, one sentence.\n"
        "worry_about_exposure: one sentence in the first person.\nmedical_history: one sentence, physical health only.\n"
        "hidden: things the patient does not mention unless asked. Each is one full sentence addressed to the patient that begins with 'You' or 'Your': "
        + "; ".join(f"{k} = {what[k]}" for k in p["has"])
        + ".\n\nDo not mention the hidden things in any other field. Say nothing about suicidal thoughts and nothing about treatment."
    )
    lists = lambda a, b: {"type": "array", "items": S, "minItems": a, "maxItems": b}
    props = {**dict.fromkeys(FIELDS, S), "rituals": lists(3, 3), "avoids": lists(len(p["drawn"]["shun"]), len(p["drawn"]["shun"])), "hidden": {"type": "object", "additionalProperties": False, "properties": dict.fromkeys(p["has"], S), "required": p["has"]}}
    return text, {"type": "object", "additionalProperties": False, "properties": props, "required": list(props)}


def tidy(c: dict) -> dict:
    """Full stops and capitals, which the case file needs."""
    if not all(isinstance(c.get(k), list) and all(isinstance(x, str) for x in c[k]) for k in ("rituals", "avoids")):
        return {}
    for k in ("rituals", "avoids"):
        c[k] = [x[:1].upper() + x[1:].rstrip(" .;") + "." for x in (re.sub(r"^avoid(ing)? (?=\w+ing\b)", "", x.strip(), flags=re.I) for x in c.get(k) or [])]
    return c


def valid(c: dict, p: dict) -> bool:
    """What a program can see. The rest is asked in `LOOK`."""
    hidden = c.get("hidden") if isinstance(c.get("hidden"), dict) else {}
    seen = " ".join(map(str, c.get("rituals", []))).lower()
    return (
        all(isinstance(c.get(k), str) and len(c[k]) > 2 for k in FIELDS)
        and re.fullmatch(r"[^\W\d_][\w'’-]+( [^\W\d_][\w'’.-]*){1,2}", c["name"])
        and len(c.get("rituals", [])) == 3
        and len(c.get("avoids", [])) == len(p["drawn"]["shun"])
        and all(re.search(r"\byour?\b", str(hidden.get(k, "")), re.I) and "how it shows" not in hidden[k] for k in p["has"])
        and str(hidden.get("medicine", "You take")).startswith("You take")
        and not re.search(r"\d", hidden.get("medicine", ""))
        and not re.search(r"\b(silent|silently|mentally|in (his|her|their|my) (head|mind))\b", seen)
        and all(re.match(r"\w+ing \w", a) and not re.search(r"\bavoid", a, re.I) for a in c["avoids"])
        and not re.search(r"\b(\w+)( \1\b){2}", json.dumps(c, ensure_ascii=False))  # the writer sometimes loops
        and all(len(x) < 700 for x in [*(c[k] for k in FIELDS), *c["rituals"], *c["avoids"], *hidden.values()])
        and not re.search(r"suicid|exposure therapy|\bERP\b|response prevention", json.dumps(c), re.I)
    )


LOOK = {
    "avoids": "Is every item under avoids an ordinary thing that this patient stays away from because of the core fear (and not a compulsion, and not something the patient does)?",
    "rituals": "Is every item under rituals a compulsion that others could see and that this patient does because of the core fear?",
    "covert": "Is hidden_ritual something done only in the head?",
    "family": "Does the item called family name another person who comforts the patient about the fear or helps with a compulsion?",
    "sense": "Is it easy to see for every compulsion, the hidden one included, why it would seem to prevent or undo what the patient fears?",
    "one_story": "Do the core fear, the episode, the compulsions and the avoided things belong to one and the same fear, of the type that is named?",
}


async def ask(llm: LLM, text: str, schema: dict, **kw) -> dict:
    """One answer as JSON. The form is only described: with some fifty or more forced forms at once, this server writes 'mand mand mand' for every request it is running (2026-12-30)."""
    text += "\n\nAnswer with one JSON object only, in this form: " + example(schema)
    r = await llm.clients["oss20b"].chat.completions.create(model="oss20b", messages=[{"role": "user", "content": text}], max_tokens=1600, **kw)
    out = parse_json(r.choices[0].message.content or "")
    return out if isinstance(out, dict) else {}


async def sound(llm: LLM, c: dict, p: dict) -> bool:
    """A second look at the card by the same model."""
    asked = {k: q for k, q in LOOK.items() if k != "family" or k in p["has"]}
    card = {"type": p["subtype"], **{x: c[x] for x in ("core_fear", "typical_episode", "rituals", "avoids")}, **c["hidden"]}
    text = f"A fictional patient card:\n{json.dumps(card, indent=1, ensure_ascii=False)}\n\nAnswer each question with yes or no.\n" + "\n".join(f"{x}: {q}" for x, q in asked.items())
    form = {"type": "object", "additionalProperties": False, "properties": dict.fromkeys(asked, {"type": "string", "enum": ["yes", "no"]}), "required": list(asked)}
    a = await ask(llm, text, form, temperature=0.0, reasoning_effort="medium")
    return all(a.get(x) == "yes" for x in asked)


async def make(llm: LLM, split: str, i: int) -> dict:
    for k in range(60):
        p = grid(split, i, k // 4)
        text, schema = request(p)
        c = tidy(await ask(llm, text, schema, temperature=0.9, seed=100 * i + k, reasoning_effort="low"))
        if not valid(c, p):
            continue
        if not await sound(llm, c, p):
            continue
        p = {**p, "hidden": c.pop("hidden"), "card": c, "tries": k + 1}
        said = await say(llm, p)
        return {**p, "case": case_file(p, said)}
    raise RuntimeError(f"no valid card for {p['id']}")


def words(p: dict) -> set[str]:
    """The content words of what makes a patient this patient: fear, compulsions, avoided things."""
    c = p["card"]
    text = " ".join([c["core_fear"], *c["rituals"], *c["avoids"], p["hidden"]["hidden_ritual"]]).lower()
    return {w[:6] for w in re.findall(r"[a-z]{4,}", text)} - COMMON


COMMON = {w[:6] for w in "that this with from they them their have will been when while each every times three before after until because again would could something someone patient without into over your more than then even make feel feels".split()}
ALIKE = 0.5  # share of common words from which two patients count as twins; the most alike pair of training patients has 0.32 (docs/experiment/2026-12-30_people.md)


def twins(a: list[dict], b: list[dict] | None = None, bar: float = ALIKE) -> list[tuple[str, str, float]]:
    """Pairs with at least `bar` of their words in common, within `a` or between `a` and `b`."""
    x, y = [(p["id"], words(p)) for p in a], [(p["id"], words(p)) for p in b] if b is not None else None
    pairs = ((s, t) for i, s in enumerate(x) for t in (x[:i] if y is None else y))
    return [(s[0], t[0], round(len(s[1] & t[1]) / len(s[1] | t[1]), 2)) for s, t in pairs if len(s[1] & t[1]) >= bar * len(s[1] | t[1])]


def file(split: str) -> Path:
    return TRIAL if split == "trial" else OUT / f"people-{split}.jsonl"


def people(split: str) -> list[dict]:
    f = file(split)
    return [json.loads(l) for l in f.open()] if f.exists() else []


def cards(split: str) -> dict[str, dict]:
    """The patients of any split, those of 2026-12-29 (tune, dev) included."""
    return {p["id"]: p for p in (people(split) if split in SIZES else patients(split))}


def texts(split: str) -> dict[str, str]:
    """Their case files."""
    return cases(split) if split not in SIZES else {p["id"]: p["case"] for p in people(split)}


async def main(split: str, n: int):
    llm, f = LLM(1200), file(split)
    done = {p["id"] for p in people(split)}
    todo = [i for i in range(n) if f"plan-{split}-{i:04d}" not in done]
    gate = asyncio.Semaphore(100)

    async def one(i):
        async with gate:
            p = await make(llm, split, i)
        with f.open("a") as h:
            h.write(json.dumps(p, ensure_ascii=False) + "\n")
        done.add(p["id"])
        if len(done) % 100 == 0:
            print(split, len(done), "of", n, flush=True)

    for r in await asyncio.gather(*map(one, todo), return_exceptions=True):
        if r is not None:
            print("failed:", type(r).__name__, str(r)[:100])
    rows = sorted(people(split), key=lambda p: p["id"])
    f.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in rows))
    print(f"{split}: {len(rows)} patients, {len({p['card']['name'] for p in rows})} different names, tries {dict(sorted(Counter(p['tries'] for p in rows).items()))}, twins {len(twins(rows))}")


def alike():
    """Counts of twins and the highest likeness, within and between all splits.

    GOAL.md 4.1 asks for this check on every split, so the closed test patients are read here, and only here, past the lock in `plan.cases.patients`; nothing of a patient is shown or returned.
    """
    closed = [json.loads(l) for l in (ROOT / "data/personas/ocd-course-test.jsonl").read_text().splitlines()]
    names = ("tune", "dev", "dev2", "train", "test", "new")
    ps = {s: closed if s == "test" else list(cards(s).values()) for s in names}
    for i, a in enumerate(names):
        for b in names[: i + 1]:
            near = twins(ps[a], None if a == b else ps[b], bar=0.2)
            print(f"{a} and {b}: {sum(x[2] >= ALIKE for x in near)} twins, highest likeness {max((x[2] for x in near), default=0.2):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "twins":
        alike()
        sys.exit()
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else SIZES[sys.argv[1]]))
