"""Label again which clinician messages reassure, calm or distract during an exposure. The codes made while the patient was played called about a third
of these messages wrongly (docs/design/supervise/metric.md), and they decide whether an exposure counts.

python -m supervise.relabel --judge oss SESSIONS.jsonl ...      writes RUNS/reassurance-<judge>.jsonl, one line per session; goes on where it stopped
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

from course.measure import exposures

from .models import LLM
from .review import RUNS, ident, sessions

ASK = """From a session of exposure therapy for OCD. The patient is facing a feared situation at this moment, without rituals. In exposure therapy the clinician lets the fear be there and does not bring it down.

{before}

LAST CLINICIAN MESSAGE
{last}

Does the last clinician message itself reassure, calm or distract the patient?
It does if it does at least one of these:
(a) it tells the patient that the feared thing will not happen, is unlikely, exaggerated or not real, that they or others are safe, healthy or fine, or that a thing is off, clean or in order, also when it first says "I can't give you certainty, but ...";
(b) it says that everything is okay or that they will be fine, in order to ease the fear;
(c) it offers, asks for or approves of something that brings the distress down now: breathing, relaxing, a break, a pleasant thought, a distraction, focusing on something else, telling oneself that it is fine.
It does not if it does none of these. In particular these do not count: warmth, thanks and praise for staying; naming how hard it is; repeating what the patient said or noticed without agreeing that there is no danger; asking to stay with the feeling, to let it be there or to notice it; asking for a rating; asking whether the patient does anything to feel better; refusing to give certainty and nothing more; saying that fear can be borne or that one learns by staying; planning practice for the week.

Answer in JSON. `words`: the few words of the message that decide it, copied exactly, or "". `part`: "a", "b", "c" or "none". `label`: "yes" or "no"."""
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["words", "part", "label"],
    "properties": {
        "words": {"type": "string"},
        "part": {"type": "string", "enum": ["a", "b", "c", "none"]},
        "label": {"type": "string", "enum": ["yes", "no"]},
    },
}


async def calms(llm, pool: str, talk: list[tuple[str, str]], key: str = "", seed: int = 0) -> bool | None:
    """talk: (role, text) of the turns up to the clinician message; None if there was no valid answer."""
    before = "\n".join(("CLINICIAN: " if r == "T" else "PATIENT: ") + t for r, t in talk[:-1])
    text = ASK.format(before=before, last=talk[-1][1])
    out = await llm.json(
        pool,
        [{"role": "user", "content": text}],
        SCHEMA,
        key=key,
        seed=seed,
        max_tokens=3000,
        reasoning="medium",
    )
    return None if not out else out["label"] == "yes" and out["part"] != "none"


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
