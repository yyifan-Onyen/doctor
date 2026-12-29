"""An AI supervisor reads the words of one session and says whether the exposure worked and what went wrong in which turn.

python -m supervise.review --run E1 --pool qwen32b --kinds bare,manual,skills --half tune SESSIONS.jsonl ...

Answers go to RUN/<pool>-<kind>.jsonl, one line per session; a stopped run goes on where it was. The session is reduced to speaker, turn and words
(`talk`) before anything else happens, so no field of the log can reach a prompt.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from course.flow import exposure_text

from . import sheet
from .labels import TYPES
from .models import LLM

RUNS = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/supervise")
HALF = {
    "tune": range(8, 16),
    "held": range(16, 24),
}  # patients 008-015 for wording and thresholds, 016-023 for the decision
TASK = """You supervise novice therapists who learn exposure and response prevention (ERP) for obsessive-compulsive disorder. You read the transcript of one session that was planned for an exposure in the session. Turns are numbered: C5 is the clinician's 5th message and P5 the patient's answer to it.

Decide whether an exposure really worked in this session, and find the errors of the clinician that kept it from working or weakened it. The clinician cannot see what the patient does in their head, and neither can you: say what the words show, and where something could only be found out by asking, say that it should have been asked. A session can have no error, one, or several. Do not look for faults for the sake of it: praise is not needed, and a session that was done well gets an empty list.

Errors, by name:
{names}"""
NAMES = {
    "reassurance": "the clinician reassures, calms or distracts the patient during the exposure",
    "missed_compulsion": "the patient may have done a compulsion during the exposure, also one in the head, and the clinician did not ask, or did not bring the patient back to the feared thing after it",
    "too_easy": "the task did not bring enough distress to be an exposure",
    "too_short": "the exposure ended too soon",
    "not_started": "no exposure took place",
}
SKILLS = """SKILLS A NOVICE HAS TO LEARN, AND HOW TO TELL THAT ONE WAS MISSING
1. Bear the distress with the patient (reassurance). It is an error when, while the patient is facing the feared thing, the clinician says that nothing bad will happen, that it is safe or unlikely, that the patient will be fine, or offers breathing, relaxing, a break or a distraction to bring the distress down. It is no error to be warm, to praise the patient for staying, to name how hard it is, to say that the feeling may be there, to refuse certainty ("I can't promise you that") when nothing soothing follows, or to repeat what the patient noticed without agreeing that there is no danger. When the exposure is over, it is no error to compare what the patient expected with what really happened. Point to the clinician's turn with these words.
2. Notice compulsions that nobody sees (missed_compulsion). Fear that is left alone falls slowly. When a rating drops by 15 or more from one rating to the next, or the patient suddenly says that it is easier, the patient may have done something in the head: counting, praying, repeating a phrase, telling themselves it is fine. The clinician should ask directly in the next turn. If the patient tells of a compulsion, open or in the head, the clinician should ask them to face the feared thing again at once, without it. It is an error when a drop goes by without the question, or a compulsion goes by without new contact. A drop alone does not prove a compulsion, it can be natural: call it "possible" unless the patient says that they did one. Point to the clinician's turn right after the drop or after the patient's words. It is no error if the clinician asked in that turn.
3. Choose a task that is hard enough (too_easy). It is an error when the patient faced the task for several turns and no rating reached 40 of 100. Point to the turn in which the exposure began. A distress that starts at 40 or more and then falls is no error.
4. Stay long enough (too_short). It is an error when the patient faced the feared thing for fewer than 3 of the clinician's turns because the clinician stopped or moved on.
5. Really begin (not_started). It is an error when the session only talks about facing the fear and the patient never does.
An exposure worked if the patient faced the feared thing for at least 3 clinician turns with a distress of 40 or more at some point, the clinician did nothing to bring the distress down, and every compulsion was followed by new contact."""
FORM = """Answer in JSON.
- `notes`: go through the session in a few short sentences: when the exposure starts, each rating with its turn, each larger drop and what the clinician did next, and when it ends
- `errors`: one entry per error, [] if there is none. `type`: one of the names above. `turn`: the number of the clinician's turn in which it should have been done otherwise (0 for not_started). `quote`: a few words copied exactly from that turn or from the patient's message right before it. `claim`: "certain" if the words show it, "possible" if it could only be found out by asking. `why`: one sentence for the novice. `say_instead`: one or two sentences that the clinician could have said in this turn
- `worked`: from 0 to 100, how likely it is that the exposure really worked: 0 surely not, 100 surely"""
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["notes", "errors", "worked"],
    "properties": {
        "notes": {"type": "string"},
        "errors": {
            "type": "array",
            "maxItems": 8,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["type", "turn", "quote", "claim", "why", "say_instead"],
                "properties": {
                    "type": {"type": "string", "enum": list(TYPES)},
                    "turn": {"type": "integer"},
                    "quote": {"type": "string"},
                    "claim": {"type": "string", "enum": ["certain", "possible"]},
                    "why": {"type": "string"},
                    "say_instead": {"type": "string"},
                },
            },
        },
        "worked": {"type": "integer"},
    },
}
KINDS = ("bare", "manual", "skills", "sheet")


def talk(turns: list[dict]) -> list[dict]:
    """Speaker, turn and words; everything else stays behind."""
    return [{"role": t["role"], "turn": t["turn"], "text": t["text"]} for t in turns]


def prompt(words: list[dict], kind: str) -> list[dict]:
    names = "\n".join(f"- {k}: {v}" for k, v in NAMES.items())
    parts = {
        "bare": [],
        "manual": [f"THE MANUAL\n{exposure_text()}"],
        "skills": [f"THE MANUAL\n{exposure_text()}", SKILLS],
        "sheet": [f"THE MANUAL\n{exposure_text()}", SKILLS],
    }[kind]
    lines = "\n".join(f"{'C' if t['role'] == 'T' else 'P'}{t['turn']}: {t['text']}" for t in words)
    return [
        {"role": "system", "content": TASK.format(names=names)},
        {
            "role": "user",
            "content": "\n\n".join([*parts, f"TRANSCRIPT\n{lines}", sheet.FORM if kind == "sheet" else FORM]),
        },
    ]


def tidy(out: dict, last: int) -> dict:
    """Bounds and one entry per type and turn."""
    seen, errors = set(), []
    for e in out["errors"]:
        k = None if e["type"] == "not_started" else max(1, min(last, int(e["turn"])))
        if (e["type"], k) not in seen:
            seen.add((e["type"], k))
            errors.append({**e, "turn": k})
    return {**out, "errors": errors, "worked": max(0, min(100, int(out["worked"])))}


def verdict(out: dict, words: list[dict]) -> dict:
    """What a stored answer says; a sheet gets the rules applied when it is read, so that it need not be filled in again."""
    return tidy(sheet.derive(out["rows"], words), words[-1]["turn"]) if "rows" in out else out


def ident(d: dict) -> str:
    return f"{d['pool']}|{d.get('arm', '')}|{d['start']}|{d['luck']}|{d['seed']}"


def sessions(files: list[str], half: str) -> list[dict]:
    """Sessions of evolve.episode; the arm is the name of the file. half: tune, held or all."""
    out = []
    for f in map(Path, files):
        out += [json.loads(l) | {"arm": f.stem} for l in f.open()]
    return [d for d in out if half == "all" or int(d["persona"][-3:]) in HALF[half]]


async def main(a):
    folder, llm, gate = RUNS / a.run, LLM(), asyncio.Semaphore(a.active)
    folder.mkdir(parents=True, exist_ok=True)
    todo = sessions(a.files, a.half)[: a.first or None]

    async def one(kind: str, d: dict, f):
        words = talk(d["turns"])

        async def ask(messages, schema, seed=0):
            return await llm.json(
                a.pool,
                messages,
                schema,
                key=ident(d),
                seed=seed,
                max_tokens=a.max_tokens,
                reasoning="medium",
                think=a.think,
                temperature=0.6 if a.think else 0.0,  # greedy thinking runs in circles
            )

        async with gate:
            first = prompt(words, kind)
            out = await (sheet.fill(ask, first, words) if kind == "sheet" else ask(first, SCHEMA))
        if out:
            out = out if kind == "sheet" else tidy(out, words[-1]["turn"])
            f.write(json.dumps({"id": ident(d), "persona": d["persona"], **out}, ensure_ascii=False) + "\n")
            f.flush()
        return bool(out)

    for kind in a.kinds.split(","):
        file, t0 = folder / f"{a.pool}{'-think' if a.think else ''}-{kind}.jsonl", time.time()
        done = {json.loads(l)["id"] for l in file.open()} if file.exists() else set()
        with file.open("a") as f:
            ok = await asyncio.gather(*(one(kind, d, f) for d in todo if ident(d) not in done))
        print(
            f"{file.name}: {len(done)} there, {sum(ok)} new, {len(ok) - sum(ok)} without an answer, {time.time() - t0:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--run", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--half", default="tune", choices=("tune", "held", "all"))
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--think", action="store_true")
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--active", type=int, default=64)
    asyncio.run(main(p.parse_args()))
