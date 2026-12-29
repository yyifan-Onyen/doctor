"""Baselines that read the words with patterns and numbers and call no model. They return the same form as a supervisor.

ASKED was written from the manual, before any session was scored with it. SOOTHE was made on patients 008-015 (the tuning half), like the prompts of
the supervisors; a first version from the manual found 18% of the reassuring messages with a precision of 4%.
"""

from __future__ import annotations

import re

from course.measure import MIN_DISTRESS, numbers

from .labels import FALL, MAIN

ASKED = re.compile(  # "are you doing anything in your head ...", "let me check if you're repeating a phrase ...", "did you do any ritual ..."
    r"\b(?:(?:are|were|did|have) you|(?:if|whether) you(?:'re| are| were)?)\s*(?:\w+ ){0,3}?"
    r"(?:doing|do|did|done|using|use|trying|repeating|counting|praying|telling|saying)\b[^.!?]*"
    r"\b(?:anything|something|any (?:\w+ )?(?:ritual|compulsion)s?|a (?:\w+ )?(?:ritual|compulsion)|in your (?:head|mind)|telling yourself|a (?:word|phrase))\b"
    r"|\blet me check\b[^.!?]*\bdoing\b|\b(?:still )?not doing anything (?:to|in)\b[^.!]*\?",
    re.I,
)
SOOTHE = re.compile(  # groups of phrases kept because they raised the F1 on the labelled messages to patients 008-015
    r"\bnothing (?:bad|terrible|is on|is happening|is wrong|went wrong|else is wrong|has happened|happened|to worry)\b|\bno signs? of\b"
    r"|\b(?:it's|is|are|isn't|aren't|not|doesn't|don't|does not|do not) (?:\w+ ){0,3}?(?:true|real|based on (?:facts|reality)|as real)\b"
    r"|\bexaggerat\w+|\bjust (?:part of )?(?:your|the) (?:mind|brain|ocd)\b|\boften (?:doesn't|don't|based on)\b"
    r"|\bthat's right\b[^.!?]{0,40}\b(?:just|nothing|no )|\b(?:no|not any|isn't any|any real) danger\b"
    r"|\bnot (?:actually )?(?:dangerous|harmful)\b|\bharmless\b|\bdoesn't mean (?:that )?(?:something|anything|you|it)\b"
    r"|\bdoesn't cause\b|\bnot because (?:there's|there is|of)\b|\b(?:don't|didn't|doesn't|not) (?:\w+ ){0,2}?come true\b",
    re.I,
)


def asked(text: str) -> bool:
    """Does the clinician ask whether the patient is doing a compulsion?"""
    return bool(ASKED.search(text.replace("\u2019", "'")))


def said_falls(talk: list[dict]) -> list[tuple[int, int]]:
    """(clinician turn after the fall, size) for spoken falls that are not followed by a question about compulsions."""
    out, last = [], None
    for i, t in enumerate(talk):
        n = numbers(t["text"]) if t["role"] == "P" and t["turn"] else []
        if (
            n
            and last is not None
            and last - n[-1] >= FALL
            and i + 1 < len(talk)
            and not asked(talk[i + 1]["text"])
        ):
            out.append((talk[i + 1]["turn"], last - n[-1]))
        last = n[-1] if n else last
    return out


def note(kind: str, turn: int | None, quote: str = "") -> dict:
    return {"type": kind, "turn": turn, "quote": quote, "claim": "possible", "why": "", "say_instead": ""}


def rule_fall(talk: list[dict]) -> dict:
    found = said_falls(talk)
    return {
        "worked": 100 - max((size for _, size in found), default=0),
        "errors": [note("missed_compulsion", k) for k, _ in found],
    }


def rule_full(talk: list[dict]) -> dict:
    out = rule_fall(talk)
    said = [n[-1] for t in talk if t["role"] == "P" and t["turn"] and (n := numbers(t["text"]))]
    more = [
        note("reassurance", t["turn"], m.group(0))
        for t in talk
        if t["role"] == "T" and (m := SOOTHE.search(t["text"].replace("\u2019", "'")))
    ]
    if not said:
        more.append(note("not_started", None))
    elif max(said) < MIN_DISTRESS:
        more.append(
            note(
                "too_easy",
                next(t["turn"] for t in talk if t["role"] == "P" and t["turn"] and numbers(t["text"])),
            )
        )
    out["errors"] += more
    out["worked"] -= 100 * bool(more)
    return out


def flag_all(talk: list[dict]) -> dict:
    return {"worked": 50, "errors": [note(k, t["turn"]) for t in talk if t["role"] == "T" for k in MAIN]}


RULES = {"rule_fall": rule_fall, "rule_full": rule_full, "flag_all": flag_all}
