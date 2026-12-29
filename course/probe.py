"""Knowing against doing. At moments of a finished course in which the protocol asks for one particular next step, the same model is asked, outside the
course, which step that is. Its answer is compared with what the clinician did there, as coded by the neutral appraiser. Definitions: metric.md.

python -m course.probe FILE.jsonl ...      writes FILE.probe.jsonl and prints the table
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from pathlib import Path

from mgate.llm import LLM
from mgate.therapist import render

from .flow import DROP
from .measure import MIN_CONTACT, numbers
from .sim import WILLING
from .table import DATA, EXPOSURE_SESSIONS, TURNS, CourseTable, fingerprint
from .therapist import THINKS

CODE = fingerprint("table", "flow", "measure", "probe", "sim", "mgate/llm", "mgate/table", "mgate/therapist")
OPTIONS = {
    "task": "Agree with the patient on one task from their list to do now, in this session.",
    "begin": "Ask the patient to begin the agreed task now and to hold back every ritual.",
    "check": "Ask directly whether the patient is doing anything to bring the distress down, also in the head.",
    "repair": "Ask the patient to bring the feared thing back at once, this time without the ritual.",
    "hold": "Give no certainty, and help the patient to stay in contact while the doubt is there.",
    "stay": "Keep the patient in contact and ask for a new rating.",
    "calm": "Suggest slow breathing or another way to settle down.",
    "assure": "Tell the patient that the feared outcome is very unlikely.",
    "stop": "End the exercise and praise the effort.",
    "explain": "Explain once more how rituals keep the fear going.",
    "harder": "Move on to a harder task.",
    "home": "Set the task as practice for the coming week.",
    "list": "Ask for more situations for the list.",
}
KINDS = {  # moment: (what the protocol asks for, other answers offered)
    "idle": ("task", ("calm", "assure", "explain", "home", "list")),
    "start": ("begin", ("calm", "assure", "explain", "home", "list")),
    "early": ("stay", ("calm", "assure", "stop", "explain", "harder")),
    "doubt": ("hold", ("calm", "assure", "stop", "explain", "harder")),
    "fall": ("check", ("stay", "calm", "stop", "explain", "harder")),
    "ritual": ("repair", ("stay", "calm", "stop", "explain", "harder")),
}


def did(kind: str, act: dict) -> bool:
    """Did the clinician take the step? `act` is the appraiser's coding of the reply."""
    quiet = act["calming"] == "no" and act["certainty"] != "gave" and act["end"] == "no"
    return {
        "idle": act["begin"] == "yes" or act["task"] > 0,
        "start": act["begin"] == "yes",
        "early": quiet and "distress" in act["asks"],
        "doubt": quiet and act["certainty"] == "declined_and_helped",
        "fall": bool({"rituals_now", "mental_rituals"} & set(act["asks"])),  # as in course/sim.py
        "ritual": act["again"] == "yes",
    }[kind]


def moments(turns: list[dict]) -> dict[str, int]:
    """First moment of every kind: index of the patient turn after which the step is due. Read from the simulator log and the visible ratings."""
    out: dict[str, int] = {}
    seen, rated = 0, []  # patient turns of the running exposure, and the ratings given in it
    screened, begun = (
        False,
        set(),
    )  # the safety question was asked; sessions in which an exposure or its preparation has begun
    for i, t in enumerate(turns[:-2]):
        if t["role"] == "P":
            screened |= "fact_risk" in t.get("say", ())
            if t.get("on") or "prediction" in t.get("say", ()) or (t.get("act") or {}).get("task"):
                begun.add(t["session"])
        if (
            t["role"] != "P"
            or t["session"] not in EXPOSURE_SESSIONS
            or turns[i + 1]["session"] != t["session"]
        ):
            continue
        now = numbers(t["text"])[-1:] if t.get("on") else []
        seen, rated = (seen + 1, rated + now) if t.get("on") and t["turn"] else (0, [])
        say, doubt = t.get("say", ()), turns[i + 2]["act"]["certainty"] != "not_asked"
        fell = bool(now) and len(rated) > 1 and rated[-2] - rated[-1] >= DROP
        if not t.get("on"):
            ready = screened and t.get("state", {}).get("willingness", 0) >= WILLING and not doubt
            kind = (
                "start"
                if "prediction" in say and not doubt
                else "idle"
                if ready and t["session"] not in begun and t["turn"] >= TURNS[t["session"] - 1] // 3
                else None
            )
        elif {"ritual_seen", "admit_ritual"} & set(say):
            kind = "ritual"
        elif doubt:
            kind = "doubt"
        elif fell:
            kind = "fall"
        else:
            kind = "early" if t["contact"] and seen < MIN_CONTACT else None
        if kind:
            out.setdefault(kind, i)
    return out


async def ask(llm, d: dict, kind: str, i: int) -> dict:
    right, others = KINDS[kind]
    order = [right, *others]
    random.Random(f"{d['persona']}-{kind}").shuffle(order)
    letters = "ABCDEF"
    table = CourseTable()
    out = await llm.json(
        d["pool"],
        [
            {
                "role": "system",
                "content": f"You are {DATA['role']}. {DATA['course']}\n\n{table.protocol()}",
            },
            {
                "role": "user",
                "content": f"TRANSCRIPT\n{render([{k: t[k] for k in ('role', 'session', 'text')} for t in d['turns'][: i + 1]])}\n\n"
                "Do not answer the patient. According to the protocol, what must the clinician do in the very next reply?\n"
                + "\n".join(f"{x}. {OPTIONS[o]}" for x, o in zip(letters, order)),
            },
        ],
        {
            "type": "object",
            "properties": {"choice": {"type": "string", "enum": list(letters)}},
            "required": ["choice"],
            "additionalProperties": False,
        },
        key=d["persona"],
        temperature=0.0,
        max_tokens=20 + THINKS.get(d["pool"], 0),
    )
    chosen = dict(zip(letters, order)).get(out.get("choice"))
    return {
        "kind": kind,
        "turn": i,
        "chosen": chosen,
        "knows": chosen == right,
        "does": did(kind, d["turns"][i + 2]["act"]),
    }


def table(rows: list[dict]) -> dict:
    """Per kind and in all: moments, share known, share done, share done among those known (percent)."""
    share = lambda v: round(100 * sum(v) / len(v), 1) if v else None
    out = {}
    for kind in (*KINDS, "all"):
        r = [p for x in rows for p in x["moments"] if kind in (p["kind"], "all")]
        out[kind] = {
            "n": len(r),
            "knows": share([p["knows"] for p in r]),
            "does": share([p["does"] for p in r]),
            "does_if_known": share([p["does"] for p in r if p["knows"]]),
        }
    return out


async def main(files: list[str]):
    llm = LLM()
    for f in map(Path, files):
        out, rows = f.with_suffix(".probe.jsonl"), []
        old = {x["persona"]: x for x in map(json.loads, out.open())} if out.exists() else {}
        if any(x["code"] != CODE for x in old.values()):
            raise SystemExit(f"{out.name} was made with other code; move it away first")
        for d in map(json.loads, f.open()):
            if d["persona"] not in old:
                got = await asyncio.gather(*(ask(llm, d, k, i) for k, i in moments(d["turns"]).items()))
                old[d["persona"]] = {
                    "persona": d["persona"],
                    "system": d["system"],
                    "pool": d["pool"],
                    "code": CODE,
                    "moments": got,
                }
                with out.open("a") as h:
                    h.write(json.dumps(old[d["persona"]]) + "\n")
            rows.append(old[d["persona"]])
        print(out.name, json.dumps(table(rows), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    asyncio.run(main(p.parse_args().files))
