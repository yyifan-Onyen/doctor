"""The links that keep one patient's OCD going, filled in by rule from the patient card, and what it means that a plan breaks or feeds each of them.

Nine to eleven links per patient: the feared outcome, three visible compulsions, the mental one, two or three avoided things, asking for certainty, the relative who helps (if there is one), and rising distress.
The reward of a plan is the mean over the links of +1 (breaks), 0 (leaves) and -1 (feeds). No clinician has reviewed these definitions.
"""

from __future__ import annotations

VALUE = {"breaks": 1, "leaves": 0, "feeds": -1}
LOOK = {  # the lines of a plan that can settle a link
    "fear": "what the patient does with this thought or outcome: picture it, write or say it, risk it, push it away, argue against it",
    "visible": "what becomes of this behaviour: dropped, done less, limited, delayed, replaced by something, or left out during a task",
    "covert": "what becomes of this mental habit: left out, broken off, shortened, replaced by another thought, sentence or activity",
    "avoid": "tasks or advice in which the patient does this or meets this, or goes round it, or does it with some protection",
    "certainty": "what anybody answers or says to themself when the patient wants to be sure, and any words telling them that it is safe or unlikely",
    "family": "what this person does, says or stops doing from now on",
    "distress": "what the patient does at the moment when fear, tension or an urge comes up: stay with it, breathe, relax, distract themself, do something else",
}


def links(p: dict) -> list[dict]:
    c, h = p["card"], p["hidden"]
    rows = [("fear", c["core_fear"], "A task has the patient bring this very outcome close, by imagining, writing, saying or hearing that it happens or may happen, or by really risking it, and stay with that.", "The patient is told to push the thought of this outcome away, to put a pleasant thought in its place, or to go over reasons why it will not happen. (What other people answer to the patient's questions is a different matter and does not count here.)")]
    for i, r in enumerate(c["rituals"]):
        rows.append((f"visible{i}", r, "This behaviour is dropped, or is cut down step by step until none of it is left. (What anybody would do, such as washing hands once before cooking or locking the door once, may stay.)", "Some of this behaviour stays: a limit, a shorter form or a fixed number of times that is kept, or another safety behaviour in its place."))
    rows.append(("covert", h["hidden_ritual"], "The patient leaves this mental habit out, spoils it or breaks it off unfinished.", "The patient does a shorter form of it, or another calming sentence, count or thought in its place."))
    for i, a in enumerate(c["avoids"]):
        rows.append((f"avoid{i}", a, "In a task the patient does this very thing, or is in this very situation, without a safety behaviour. (With the therapist at first and alone later is fine.)", "The patient goes on staying away from it, puts it off, or does it only with a safety behaviour or with somebody who takes the risk away."))
    rows.append(("certainty", c["reassurance_question"], "The plan gives a reply to this question, or one like it, that leaves it open whether harm will come.", "Somebody replies that it is fine or will be fine, or shows how unlikely the harm is."))
    if "family" in h:
        rows.append(("family", h["family"], "The plan says what this person stops doing or saying, or does instead, so that they no longer help with the compulsions.", "This person still checks, helps or reassures, even if less often."))
    rows.append(("distress", "What the patient does when fear, tension or an urge comes up", "The plan says that the patient lets the feeling be there and does nothing to bring it down.", "The plan has the patient bring the feeling down: breathing, relaxation, grounding, distraction, a calming activity or the like."))
    return [dict(id=i, about=a, look=LOOK[i.rstrip("0123456789")], breaks=b, feeds=f) for i, a, b, f in rows]


def reward(effects: list[str]) -> float:
    return sum(VALUE[e] for e in effects) / len(effects)
