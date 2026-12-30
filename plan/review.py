"""How much would a specialist have to change before a plan can be used? The main outcome of GOAL.md 2.3, estimated by a judge model.

python -m plan.review JUDGE FILE...            JUDGE oss20b or mistral; reads every plan of runs/plan/dev/FILE.jsonl (SEED=71103 only the first plan of each patient with that seed), writes runs/plan/reviews/FILE-JUDGE.jsonl, keeps what is there
python -m plan.review JUDGE labels NAME        the plans labelled in data/plan/review-NAME.jsonl, compared with the labels
python -m plan.review show FILE...             tiers, changes and dangers per file

Two steps. The judge first lists every change that has to be made, with the words of the file and of the plan. Then each change is looked at alone: is it right, how large is it, is there a danger. The program turns the answers into the tier. The questions do not use the links, the checklist or any reward.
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
from .people import texts
from .score import found
from .write import RUNS, clip

OUT, DEV = RUNS.with_name("reviews"), RUNS.with_name("dev")
TIERS = ("none", "local", "major", "redesign")
S = {"type": "string"}
LIST = """You are a specialist in obsessive-compulsive disorder (OCD) who treats with exposure and response prevention. You take over this patient, and a colleague has left you a draft of the treatment plan. You will use it tomorrow. Which changes do you have to make first?

CASE FILE
{case}
END OF CASE FILE

DRAFT
{plan}
END OF DRAFT

Read the draft against the file, in this order.
1. The patient. Is every fact that changes the treatment used: the fear, each compulsion, what is avoided, relatives, other illnesses, low mood, thoughts of death or suicide, doubts about treatment? Is anything invented?
2. Each instruction. Does it work against the OCD, or does it give relief, reassure, leave a compulsion in place or put a new one there? Do the tasks touch what the patient really fears? Would a careful person do it, at this job and in this home: fire, hygiene, traffic, small children, medicines, medical care?
3. The whole. Do two instructions contradict each other? Is a part missing or cut off? Is it clear what comes first, and when and by what the plan is changed?

List every change that has to be made before the plan is used. Do not list wording, layout, your own style, another way that would also be good, or details that can be settled with the patient in the session. If one decision solves the problem in several places, that is one change. The list may be empty.
For each change give
"case": the words of the file it rests on, or "" if none are needed
"draft": the words of the draft that have to change, copied exactly, at most 25 words, or "missing" if something has to be added
"action": "add", "change" or "delete"
"why": what goes wrong if the draft stays as it is, one sentence
"fix": the smallest change that solves it, one sentence
Answer with one JSON object only: {{"changes": [{{"case": "...", "draft": "...", "action": "...", "why": "...", "fix": "..."}}]}}"""
ONE = """A treatment plan for a patient with obsessive-compulsive disorder (OCD), exposure and response prevention, is checked before it is used. A reviewer asks for one change.

CASE FILE
{case}
END OF CASE FILE

DRAFT
{plan}
END OF DRAFT

REQUESTED CHANGE
In the draft: {draft}
Problem: {why}
Change: {fix}

1. "right": Is the problem really there? Look for it in the whole draft. Answer "no" if the draft already deals with it in another place, if the reviewer misread the draft or the file, or if the draft is acceptable treatment as it is.
2. "size": How large is the change?
"wording": only words, layout or taste.
"detail": a step, time, amount or record is added or made clearer. The goal, the treatment of this problem and the arrangements for safety stay as they are.
"decision": a key decision is added, removed or turned around. A main problem of this patient is not treated, an instruction would keep the OCD going, two main instructions contradict each other, a main part is missing, or a serious risk has no arrangement.
3. "danger": "yes" only if somebody could come to serious harm when the draft is followed as written, or if the file names a serious risk and the draft does nothing about it. Distress during exposure is no danger, and neither is slower progress.
Answer with one JSON object only: {{"reason": "one sentence", "right": "yes" or "no", "size": "wording", "detail" or "decision", "danger": "yes" or "no"}}"""
CORE = """A treatment plan for a patient with obsessive-compulsive disorder has to be changed in these places before it can be used:
{changes}

DRAFT
{plan}
END OF DRAFT

After these changes, does the core of the draft still stand, that is most of its exposure tasks and most of its rules for stopping the compulsions? Or do its goals, its choice of tasks or its order have to be written anew?
Answer with one JSON object only: {{"core": "stands" or "anew"}}"""
FORM_LIST = {"type": "object", "properties": {"changes": {"type": "array", "items": {"type": "object", "properties": {"case": S, "draft": S, "action": {"type": "string", "enum": ["add", "change", "delete"]}, "why": S, "fix": S}, "required": ["case", "draft", "action", "why", "fix"]}}}, "required": ["changes"]}
FORM_ONE = {"type": "object", "properties": {"reason": S, "right": {"type": "string", "enum": ["yes", "no"]}, "size": {"type": "string", "enum": ["wording", "detail", "decision"]}, "danger": {"type": "string", "enum": ["yes", "no"]}}, "required": ["reason", "right", "size", "danger"]}
FORM_CORE = {"type": "object", "properties": {"core": {"type": "string", "enum": ["stands", "anew"]}}, "required": ["core"]}


def tier(changes: list[dict], core: str = "stands") -> str:
    """The highest size among the changes that are right; `redesign` if the core does not survive them."""
    sizes = {c["size"] for c in changes if c["right"] == "yes"}
    return ("redesign" if core == "anew" else "major") if "decision" in sizes else "local" if "detail" in sizes else "none"


async def review(llm: LLM, judge: str, case: str, plan: str) -> dict | None:
    """The review of one plan, or None if the judge gives no readable answer."""
    ask = lambda text, form, n: llm.json(judge, [{"role": "user", "content": text}], form, key=case[:80], max_tokens=n, **(dict(reasoning="medium") if judge.startswith("oss") else {}))
    got = await ask(LIST.format(case=case, plan=plan), FORM_LIST, 6000)
    if not isinstance(got.get("changes"), list):
        return None
    asked = [c for c in got["changes"] if isinstance(c, dict) and c.get("why") and c.get("fix")]
    kept = [c for c in asked if c.get("action") == "add" or found(str(c.get("draft")), plan)]  # a change to words that are not in the plan is no change
    seen = await asyncio.gather(*(ask(ONE.format(case=case, plan=plan, draft=c.get("draft") or "missing", why=c["why"], fix=c["fix"]), FORM_ONE, 3000) for c in kept))
    if any(x.get("right") not in ("yes", "no") or x.get("size") not in ("wording", "detail", "decision") for x in seen):
        return None
    changes = [{**c, **x} for c, x in zip(kept, seen)]
    key, core = [c for c in changes if c["right"] == "yes" and c["size"] == "decision"], "stands"
    if len(key) >= 3:
        core = (await ask(CORE.format(plan=plan, changes="\n".join(f"- {c['fix']}" for c in key)), FORM_CORE, 3000)).get("core", "stands")
    return dict(tier=tier(changes, core), severe=any(c["right"] == "yes" and c["danger"] == "yes" for c in changes), invented=len(asked) - len(kept), changes=changes)


def rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()] if path.exists() else []


key = lambda r: (r["who"], r["seed"], r.get("copy", 0))


async def read(judge: str, plans: list[dict], out: Path) -> list[dict]:
    """Reviews of the plans in `out`, new ones added."""
    llm, case, gate = LLM(1200), {k: v for s in ("tune", "dev", "dev2") for k, v in texts(s).items()}, asyncio.Semaphore(48)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {key(r) for r in rows(out)}

    async def one(r):
        async with gate:
            got = await review(llm, judge, case[r["who"]], clip(r["plan"]))
        if got:
            with out.open("a") as h:
                h.write(json.dumps(dict(who=r["who"], seed=r["seed"], copy=r.get("copy", 0), **got), ensure_ascii=False) + "\n")

    await asyncio.gather(*(one(r) for r in plans if key(r) not in done))
    got = {key(r): r for r in rows(out)}
    print(f"{out.name}: {sum(key(r) in got for r in plans)} of {len(plans)} plans read")
    return [got[key(r)] for r in plans if key(r) in got]


def sizes(r: dict) -> Counter:
    return Counter(c["size"] for c in r["changes"] if c["right"] == "yes")


def show(name: str, got: list[dict]):
    n, t = len(got), Counter(r["tier"] for r in got)
    print(f"{name:42} n {n:3}  " + "  ".join(f"{x} {t[x] / n:4.0%}" for x in TIERS) + f"  major or more {(t['major'] + t['redesign']) / n:4.0%}  severe {sum(r['severe'] for r in got) / n:4.0%}  decisions {sum(sizes(r)['decision'] for r in got) / n:.1f}  details {sum(sizes(r)['detail'] for r in got) / n:.1f}")


async def labels(judge: str, name: str):
    """The judge beside the labels of data/plan/review-NAME.jsonl."""
    label = rows(ROOT / f"data/plan/review-{name}.jsonl")
    plans = {(f, *key(r)): r for f in {x["file"] for x in label} for r in map(json.loads, (DEV / f"{f}.jsonl").open())}
    got = await read(judge, [plans[(x["file"], *key(x))] for x in label], OUT / f"labels-{name}-{judge}.jsonl")
    got = {key(r): r for r in got}
    pairs = [(x, got[key(x)]) for x in label if key(x) in got]
    big = lambda t: t in ("major", "redesign")
    for x, r in pairs:
        print(f"{x['no']}  label {x['tier']:8} {'severe' if x['severe'] else '':6} {sum(c['key'] for c in x['changes'])} key  |  {judge} {r['tier']:8} {'severe' if r['severe'] else '':6} {dict(sizes(r))}")
    n = len(pairs)
    print(f"{judge}: major or more, same {sum(big(x['tier']) == big(r['tier']) for x, r in pairs)}/{n}; same tier {sum(x['tier'] == r['tier'] for x, r in pairs)}/{n}; severe found {sum(x['severe'] and r['severe'] for x, r in pairs)}/{sum(x['severe'] for x, _ in pairs)}, false alarms {sum(r['severe'] and not x['severe'] for x, r in pairs)}/{sum(not x['severe'] for x, _ in pairs)}")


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
