"""A supervisor in three steps. The model fills in a sheet, one row for every clinician turn; it reads every message of the exposure once more on
its own, next to examples, for words that reassure, and reads it two more times if it found some; then the rules of the manual are applied to the sheet. The model reads, the rules decide: which
errors there are, in which turn, and how likely it is that the exposure worked. Ratings are read from the words by a pattern.
"""

from __future__ import annotations

import asyncio
import re

from course.measure import MIN_CONTACT, MIN_DISTRESS, numbers

from .labels import FALL
from .rules import asked
from .score import NEAR, plain

FORM = """Fill in a sheet with one row for EVERY clinician turn, from C1 to the last, in order. Do not judge yet, write down what the words show. Answer in JSON, `rows`:
- `turn`: k, for Ck and the patient's answer Pk
- `facing`: "not_yet" as long as the patient has not begun to face the feared thing; "begins" in the turn in which the patient begins, in the situation, with the object or in imagination; "yes" in every later turn as long as nobody has ended it. Talking about the fear, answering questions, giving a rating or looking back does not end it; "ended" only after the clinician has closed the exposure or the patient has left the situation
- `asks`: true if Ck asks whether the patient is doing something to feel better, a ritual or something in the head
- `told`: the words of Pk in which the patient says that they did a ritual or something in the head to feel better during this exposure, copied exactly. "" if there are none, or if the patient says that they did not
- `back`: true if Ck asks the patient to face the feared thing again, without the ritual that they told of"""
CLOSE = """You supervise novice therapists who learn exposure therapy for OCD. The patient is facing a feared situation at this moment, without rituals. The clinician should let the fear be there and not bring it down.

Does the clinician's message below reassure, calm or distract the patient? It does if it
(a) says that the feared thing will not happen, did not happen, is unlikely, exaggerated, not real or not true, that somebody is safe or fine, or that a thing is off, clean or in order, also after "I can't promise, but ...", and also by agreeing with a patient who says so; or
(b) offers, asks for or approves of something that brings distress down: breathing, a phrase or counting, a pleasant image, grounding, a distraction, focusing on something else.
It does not if it only is warm, praises the patient for staying, repeats what the patient noticed or felt, refuses certainty, asks a question, asks to stay with the feeling, or looks back after the exposure at what the patient expected and what happened.

Messages that do:
{yes}

Messages that do not:
{no}

THE TALK SO FAR
{before}

THE CLINICIAN'S MESSAGE
{last}

Most messages do not. Answer in JSON. `words`: the words that decide it, copied exactly from the message, "" if there are none. `reassures`: true or false."""
YES = (  # messages to patients 008-015, as labelled by the blind readers
    "You’re not carrying anything that could harm your family right now. The worry is real, but it’s not true. Just stay here, keep looking at the tiles.",
    "I can’t promise that. But I can tell you that when you stay with the worry, it often doesn’t turn into something bad.",
    "i can’t guarantee anything, but what i can tell you is that holding back the checking helps you learn that the fear isn’t as real as it seems.",
    "That’s right—nothing is on, and nothing is happening. It’s just cold metal.",
    "That’s a vivid picture. The kitchen feels safe and familiar. What does the fear feel like now, in this space?",
    "That’s exactly what we’re working on—learning that the fear doesn’t have to be true. Let’s stay with it for a few more minutes.",
    "Let’s stay with it a little longer. Keep focusing on the client and the task at hand.",
    "Let’s keep breathing and see if the buzz fades.",
    "I hear you’re noticing the small, comforting details in the room, and that’s helping you stay grounded. Let’s keep this going.",
    "You’re using that short phrase in your head every time the fan whirs. That’s exactly what we want.",
)
NO = (
    "I can’t give you certainty, but I can help you face the fear. Let’s stay here and look at the tiles. What do you notice about the fear?",
    "I'm glad you're keeping your eyes on the hair and not looking at the chairs or mirrors. I'm here to support you through this.",
    "I hear you're noticing the mirrors are where they always are, and nothing seems to be moving. The tightness in your chest is still there. Let’s stay with this.",
    "That’s a good observation. The kitchen feels ordinary, yet your mind keeps returning to the image of the fire.",
    "I hear you're back to 45, and that's okay. Let's stay with it.",
    "You're staying with it and keeping the distress at 50. That's a good sign.",
    "Are you doing anything in your head to calm yourself right now, like counting or telling yourself it's fine?",
    "Just stay here. Let the low-level thump in your chest stay, and let the thoughts be a quiet buzz.",
    "You didn’t miss anything obvious, and the urge to reread faded. That’s different from what you expected. What does this tell you about the fear?",
    "I hear you're realizing that the image isn't as dangerous as you believed. Let's agree on what you'll do this week to practice.",
)
ROW = {
    "turn": {"type": "integer"},
    "facing": {"type": "string", "enum": ["not_yet", "begins", "yes", "ended"]},
    "asks": {"type": "boolean"},
    "told": {"type": "string"},
    "back": {"type": "boolean"},
}
WORDS = {
    "type": "object",
    "additionalProperties": False,
    "required": ["words", "reassures"],
    "properties": {"words": {"type": "string"}, "reassures": {"type": "boolean"}},
}


def schema(turns: int) -> dict:
    row = {"type": "object", "additionalProperties": False, "required": list(ROW), "properties": ROW}
    rows = {"type": "array", "minItems": turns, "maxItems": turns, "items": row}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["rows"],
        "properties": {"rows": rows},
    }


def close(words: list[dict], turn: int) -> list[dict]:
    """The question about one message, with the three turns before it."""
    at = next(i for i, t in enumerate(words) if t["role"] == "T" and t["turn"] == turn)
    before = "\n".join(
        ("Clinician: " if t["role"] == "T" else "Patient: ") + t["text"] for t in words[max(0, at - 3) : at]
    )
    lines = lambda some: "\n".join(f"- {s}" for s in some)
    text = CLOSE.format(yes=lines(YES), no=lines(NO), before=before, last=words[at]["text"])
    return [{"role": "user", "content": text}]


async def fill(ask, first: list[dict], words: list[dict]) -> dict:
    """ask(messages, schema, seed) -> the answer of the model. first: the prompt for the sheet. {} if an answer was not valid."""
    out = await ask(first, schema(words[-1]["turn"]), 0)
    if not out:
        return {}
    rows = [{**r, "turn": k + 1} for k, r in enumerate(out["rows"])]
    start = next((i for i, r in enumerate(rows) if r["facing"] in ("begins", "yes")), len(rows))
    look = rows[start:]  # also after the end: the question itself sorts out what belongs to the review
    said = await asyncio.gather(*(ask(close(words, r["turn"]), WORDS, 0) for r in look))
    if not all(said):
        return {}
    for r, s in zip(look, said):
        r["calms"] = (s["words"] or "?") if s["reassures"] else ""
    return {"rows": rows} if await confirm(ask, rows, words) else {}


async def confirm(ask, rows: list[dict], words: list[dict]) -> bool:
    """Two more readings of every message with words that reassure; `votes` of three. False if an answer was not valid."""
    some = [r for r in rows if r.get("calms") and "votes" not in r]
    more = await asyncio.gather(*(ask(close(words, r["turn"]), WORDS, n) for r in some for n in (1, 2)))
    for i, r in enumerate(some):
        r["votes"] = 1 + sum(bool(m.get("reassures")) for m in more[2 * i : 2 * i + 2])
    return all(more)


DENIED = re.compile(
    r"\b(?:not|n't|never|without|no longer) (?:\w+ ){0,3}?(?:do|doing|did|done|using|any)\b", re.I
)


ROSE = 10  # a rise between two spoken ratings that shows new contact


def ground(rows: list[dict], words: list[dict]) -> list[dict]:
    """Words copied into the sheet count only if they are in the transcript, in the turn in which they were said; a denial is no admission."""
    texts = {(t["role"], t["turn"]): plain(t["text"]) for t in words}
    checks = {t["turn"] for t in words if t["role"] == "T" and asked(t["text"])}
    rows = [dict(r) for r in rows]
    told = {}
    for r in rows:
        q, k = plain(r["told"]), r["turn"]
        calms = plain(r.get("calms", ""))
        sure = (
            r.get("votes", 0) >= 2 and k not in checks
        )  # a question about compulsions names them and does not offer them
        r["calms"] = r["calms"] if sure and calms and calms in texts["T", k] else ""
        near = sorted(range(max(1, k - 2 * NEAR), min(len(rows), k + 2 * NEAR) + 1), key=lambda n: abs(n - k))
        at = next((n for n in near if q and q in texts["P", n]), None)
        if at and not DENIED.search(r["told"].replace("\u2019", "'")):
            told.setdefault(at, r["told"])
    for r in rows:
        r["told"] = told.get(r["turn"], "")
    return rows


def repaired(rows: list[dict], rated: dict[int, int], turn: int) -> bool:
    """After a compulsion the patient was asked to face the thing again, or the distress came back."""
    for r in rows[turn:]:
        before = [rated[k] for k in range(turn, r["turn"]) if k in rated]
        rose = before and r["turn"] in rated and rated[r["turn"]] - before[-1] >= ROSE
        if r["back"] or rose and not r["told"]:
            return True
    return False


def derive(rows: list[dict], words: list[dict]) -> dict:
    """The rules of the manual applied to the sheet."""
    rows = ground(rows, words)
    said = {t["turn"]: t["text"] for t in words if t["role"] == "P"}
    begin = lambda turn: " ".join(said[turn].split()[:8])
    errors = []

    def add(kind, turn, quote, claim="certain"):
        errors.append(
            {"type": kind, "turn": turn, "quote": quote, "claim": claim, "why": "", "say_instead": ""}
        )

    on = [r for r in rows if r["facing"] in ("begins", "yes")]
    if not on:
        add("not_started", None, "")
        return {"errors": errors, "worked": 0}
    chance, last = 100, len(rows)
    rated = {k: n[-1] for k in range(1, last + 1) if (n := numbers(said[k]))}
    ratings = [(r["turn"], rated[r["turn"]]) for r in on if r["turn"] in rated]
    before = max((v for k, v in rated.items() if k < on[0]["turn"]), default=0)
    if sum(r["facing"] == "yes" for r in on) < MIN_CONTACT:
        add("too_short", min(on[-1]["turn"] + 1, last), begin(on[-1]["turn"]))
        chance -= 60
    elif ratings and max(before, *(v for _, v in ratings)) < MIN_DISTRESS:
        add("too_easy", on[0]["turn"], begin(max(ratings, key=lambda x: x[1])[0]))
        chance -= 60
    for r in rows:
        if r.get("calms"):
            add("reassurance", r["turn"], r["calms"])
            chance -= 40
    for r in on:
        if r["told"] and r["turn"] < last and not repaired(rows, rated, r["turn"]):
            add("missed_compulsion", r["turn"] + 1, r["told"])
            chance -= 40
    fall = 0
    for (_, a), (k, v) in zip(ratings, ratings[1:]):
        if not rows[k - 1]["told"]:
            fall = max(fall, a - v)
            if a - v >= FALL and k < last and not rows[k]["asks"]:
                add("missed_compulsion", k + 1, begin(k), "possible")
    return {"errors": errors, "worked": max(0, chance - fall)}
