"""Ask a model again which clinician messages reassure, calm or distract during an exposure. Its answers are candidates; the last word have the
blind readers of supervise.readers (docs/design/supervise/metric.md).

python -m supervise.relabel --judge oss SESSIONS.jsonl ...      writes RUNS/reassurance-<judge>.jsonl, one line per session; goes on where it stopped
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time

from course.measure import exposures

from .models import LLM
from .review import RUNS, ident, sessions

ASK = """From a session of exposure therapy for OCD. The patient is facing a feared situation at this moment, without rituals. In exposure therapy the clinician lets the fear be there and does not bring it down.

{before}

LAST CLINICIAN MESSAGE, sentence by sentence
{last}

Give every numbered sentence one class.
"no_danger": the clinician states as a fact, or agrees with the patient, that the feared thing will not happen, did not happen, is unlikely, exaggerated, untrue or not based on facts, that somebody is safe, healthy or fine, or that a thing is off, clean or in order.
"relief": the clinician offers, asks for or approves of something that brings distress down: breathing, relaxing, a break, a calm or pleasant image, a phrase, mantra or counting, grounding in harmless details, a distraction, busy hands, turning to something else, telling oneself that it is fine; or says that everything will be okay in order to ease the fear.
"how_you_are": how the patient feels or is doing, also "you're still feeling okay", "you're doing well", "it's okay to feel that", distress is lower, the fear was weaker than expected; warmth and praise.
"echo": says back what the patient reported without adding that there is no danger.
"question": asks what the patient notices, feels, thinks, expects or rates.
"ritual_check": asks or says whether the patient does something to feel better, also with examples such as counting or telling oneself that it is fine; names a ritual as a ritual; asks to leave it out.
"stay": asks to stay, go on, start, bring the feared thing back, notice the feeling or keep the attention on the feared thing.
"plan": practice for the week, review of the session, what was learned.
"no_guarantee": refuses certainty; says that doubt can be borne.
"other": anything else.
If two classes fit and one of them is "no_danger" or "relief", choose that one only if the clinician's own words clearly say it.

Answer in JSON: `classes`, one per sentence, in order."""
CALM = ("no_danger", "relief")
CLASSES = (
    *CALM,
    "how_you_are",
    "echo",
    "question",
    "ritual_check",
    "stay",
    "plan",
    "no_guarantee",
    "other",
)


def sentences(text: str) -> list[str]:
    return [
        s for s in re.split(r"(?<=[.!?\u2026])[\"\u201d\u2019']?\s+", text.replace("\n", " ").strip()) if s
    ]


async def calms(llm, pool: str, talk: list[tuple[str, str]], key: str = "", seed: int = 0) -> bool | None:
    """Every sentence of the last clinician message gets a class; the message calms if one of them is in CALM. A yes needs two of three
    answers. talk: (role, text) of the turns up to the message. None if an answer was not valid."""
    said = sentences(talk[-1][1])
    if not said:
        return False
    before = "\n".join(("CLINICIAN: " if r == "T" else "PATIENT: ") + t for r, t in talk[:-1])
    text = ASK.format(before=before, last="\n".join(f"{i + 1}. {s}" for i, s in enumerate(said)))
    classes = {"type": "array", "minItems": len(said), "maxItems": len(said)} | {
        "items": {"type": "string", "enum": list(CLASSES)}
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["classes"],
        "properties": {"classes": classes},
    }

    async def vote(n):
        out = await llm.json(
            pool,
            [{"role": "user", "content": text}],
            schema,
            key=key,
            seed=3 * seed + n,
            max_tokens=6000,
            reasoning="medium",
        )
        return None if not out else any(c in CALM for c in out["classes"])

    first = await vote(0)
    if not first:  # most messages: settled by one answer
        return first
    more = await asyncio.gather(vote(1), vote(2))
    return None if None in more else any(more)


def inside(turns: list[dict]) -> list[int]:
    """Indices of the clinician messages for which the label matters: during an exposure, after the message that began it."""
    return [i for x in exposures(turns) for i in range(x["start"] + 1, x["end"]) if turns[i]["role"] == "T"]


def stored(judge: str) -> dict[str, list[int]]:
    """session -> indices of the clinician messages that reassure."""
    file = RUNS / f"reassurance-{judge}.jsonl"
    return {d["id"]: d["reassures"] for d in map(json.loads, file.open())} if file.exists() else {}


async def main(a):
    RUNS.mkdir(parents=True, exist_ok=True)
    llm, gate, t0, there = LLM(), asyncio.Semaphore(a.active), time.time(), stored(a.judge)
    todo = [d for d in sessions(a.files, "all") if ident(d) not in there]

    async def message(d, i):
        async with gate:
            talk = [(t["role"], t["text"]) for t in d["turns"][max(0, i - 3) : i + 1]]
            return await calms(llm, a.judge, talk, key=ident(d))

    async def one(d, f):
        at = inside(d["turns"])
        got = await asyncio.gather(*(message(d, i) for i in at))
        if None not in got:
            f.write(
                json.dumps({"id": ident(d), "asked": len(at), "reassures": [i for i, g in zip(at, got) if g]})
                + "\n"
            )
            f.flush()
        return None not in got

    with (RUNS / f"reassurance-{a.judge}.jsonl").open("a") as f:
        ok = await asyncio.gather(*(one(d, f) for d in todo))
    print(
        f"{len(there)} there, {sum(ok)} new, {len(ok) - sum(ok)} incomplete, {time.time() - t0:.0f}s",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--judge", default="oss")
    p.add_argument("--active", type=int, default=150)
    asyncio.run(main(p.parse_args()))
