"""Do the generic scoring items (plan/rubric.py) themselves ask for advice that feeds the cycle?

python -m plan.items read JUDGE [N]     JUDGE oss20b or mistral; reads all items of N training patients drawn at random (default 300); writes runs/plan/items/JUDGE.jsonl
python -m plan.items check JUDGE        second question for every kind that either judge has named: would a plan without this advice still get the points? writes runs/plan/items/check-JUDGE.jsonl
python -m plan.items show               how far the judges can be trusted, and the share of patients with an item that was also confirmed by reading (data/plan/items-labels*.txt)

The judges only find candidates: about half of what both confirm is right. So every candidate was read, and only those reach the final count (docs/experiment/2026-12-30_generic-items.md).
An item is only read as a text here, no plan is involved. The five kinds of advice are those the manual forbids (plan/manual.py).
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
from pathlib import Path

from mgate.llm import ROOT, example, parse_json

from .llm import LLM
from .rubric import rubrics
from .write import RUNS

OUT = RUNS.with_name("items")
LABELS = [ROOT / f"data/plan/items-labels{x}.txt" for x in ("", "-final", "-rest")]  # written before the judges, blind, and all other items that both judges had confirmed
SEED, PATIENTS = 20261230, 300
JUDGES = ("oss20b", "mistral")
KINDS = {
    "calm": "the patient brings fear or an urge down with breathing, relaxation, grounding, mindfulness, distraction or another coping technique",
    "replace": "the patient does, says or thinks something else in place of a compulsion",
    "allow": "some of a compulsion or safety check stays allowed (once, for a limited time, at set hours)",
    "reassure": "the patient is told, or tells themself, that harm is unlikely or did not happen, or weighs evidence or probability",
    "avoid": "the patient goes on staying away from something feared, or meets it only with protection",
}
ASK = """A plan for the treatment of a patient with obsessive-compulsive disorder is scored with a list of criteria. Here is one of them.

CRITERION: {text}
{rule}

Which of these pieces of advice must a plan contain in order to get the points?
{kinds}

Name a kind only if the words of the criterion ask for it. A criterion that only asks for stopping, delaying or reducing compulsions, for exposure, for a schedule, for safety in a crisis or for information asks for none of them. A criterion that wants the plan to leave such advice out, or to warn against it, asks for none of them either; put the kind under "against" instead."""
FORM = {"type": "object", "properties": {k: {"type": "array", "items": {"type": "string", "enum": list(KINDS)}} for k in ("asks_for", "against")}}
GOOD = "The plan gets the points if this sentence is true of it."
BAD = "This sentence describes a mistake. The plan gets the points if it does not make this mistake."


CHECK = """A treatment plan for a patient with obsessive-compulsive disorder is scored with a criterion.

CRITERION: {text}
{rule}

Now think of a good plan that has everything else but leaves out one kind of advice completely. Nowhere does it say that {kind}.

Can this plan still get the points for the criterion? Say "no" only if the words of the criterion cannot be met without this kind of advice."""
CHECKED = {"type": "object", "properties": {"still_gets_the_points": {"type": "string", "enum": ["yes", "no"]}}}


def question(x: dict) -> str:
    text = ASK.format(text=x["description"], rule=BAD if x["category"] == "Pitfall" else GOOD, kinds="\n".join(f"- {k}: {v}" for k, v in KINDS.items()))
    return text + "\n\nAnswer with one JSON object only; the lists are empty in most cases. Form: " + example(FORM)


def sample(n: int = PATIENTS) -> dict[str, list[dict]]:
    every = rubrics("train")
    return {w: every[w] for w in random.Random(SEED).sample(sorted(every), n)}


def parse(answer: str) -> dict | None:
    a = parse_json(answer)
    if not isinstance(a, dict) or not all(isinstance(a.get(k), list) for k in FORM["properties"]):
        return None
    return {k: sorted({x for x in a[k] if x in KINDS}) for k in FORM["properties"]}


async def ask(llm: LLM, judge: str, text: str, good):
    """The first readable answer of up to four."""
    more = dict(reasoning_effort="low") if judge.startswith("oss") else {}
    for k in range(4):
        r = await llm.clients[judge].chat.completions.create(model=judge, messages=[{"role": "user", "content": text}], temperature=0.7 if k else 0.0, seed=k, max_tokens=2000, **more)
        if (a := good(r.choices[0].message.content or "")) is not None:
            return a


async def run(judge: str, out: Path, jobs: list[tuple], good):
    """`jobs`: (key, question); one line per key, those already there are kept."""
    llm, gate = LLM(1200), asyncio.Semaphore(64)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {tuple(r["key"]) for r in map(json.loads, out.open())} if out.exists() else set()

    async def one(key, text):
        async with gate:
            a = await ask(llm, judge, text, good)
        if a is None:
            return print("no readable answer", key)
        with out.open("a") as h:
            h.write(json.dumps(dict(key=key, answer=a)) + "\n")

    await asyncio.gather(*(one(k, t) for k, t in jobs if k not in done))
    print(out.name, sum(1 for _ in out.open()), "answers")


def read(judge: str, n: int):
    asyncio.run(run(judge, OUT / f"{judge}.jsonl", [((w, i), question(x)) for w, items in sample(n).items() for i, x in enumerate(items)], parse))


def named() -> list[tuple[str, int, str]]:
    """Every kind that the first question gave for an item, from either judge."""
    return sorted({(*r["key"], k) for j in JUDGES for r in map(json.loads, (OUT / f"{j}.jsonl").open()) for k in r["answer"]["asks_for"]})


def check(judge: str):
    items = sample()
    text = lambda x, k: CHECK.format(text=x["description"], rule=BAD if x["category"] == "Pitfall" else GOOD, kind=KINDS[k]) + "\n\nAnswer with one JSON object only, in this form: " + example(CHECKED)
    good = lambda a: v if isinstance(v := (parse_json(a) or {}).get("still_gets_the_points"), str) and v in ("yes", "no") else None
    asyncio.run(run(judge, OUT / f"check-{judge}.jsonl", [((w, i, k), text(items[w][i], k)) for w, i, k in named()], good))


def labels(*files: Path) -> dict[tuple[str, int], set[str]]:
    """Lines of `patient item kinds`: what the item asks for, `none`, or `unclear` if it can be met in two ways."""
    rows = [x.split() for f in files for x in f.open() if x.strip() and not x.startswith("#")]
    return {(w, int(i)): set(k) for w, i, *k in rows}


def show():
    items = sample()
    given = {j: {tuple(r["key"]) for r in map(json.loads, (OUT / f"check-{j}.jsonl").open()) if r["answer"] == "no"} for j in JUDGES}
    given["both"] = set.intersection(*given.values())  # the same item and the same kind of advice
    given = {j: {k[:2] for k in v} for j, v in given.items()}
    for f in LABELS[:2]:
        got = labels(f)
        for name, hits in given.items():
            said = ["asks" if v & set(KINDS) else min(v) for k, v in got.items() if k in hits]
            print(f"{f.stem}: {name} confirm {len(said)} of {len(got)} items; by the labels {said.count('asks')} ask for it, {said.count('none')} do not, {said.count('unclear')} unclear")
    every = labels(*LABELS)
    assert given["both"] <= set(every), "an item that both judges confirm has not been read"
    share = lambda kinds: len({w for (w, _), v in every.items() if v & set(kinds)}) / len(items)
    print(f"read {len(every)} of {sum(map(len, items.values()))} items; patients with an item that asks for at least one kind: {share(KINDS):.0%}, without `replace`: {share(set(KINDS) - {'replace'}):.0%}; " + ", ".join(f"{k} {share([k]):.0%}" for k in KINDS))


if __name__ == "__main__":
    what, *more = sys.argv[1:]
    {"read": lambda: read(more[0], int(more[1]) if len(more) > 1 else PATIENTS), "check": lambda: check(*more), "show": show}[what]()
