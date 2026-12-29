"""The exposure loop: which step of an exposure comes next. The wording of every step is in STEPS, and all prompt-only systems get the same text
(`exposure_text`), so the comparison is the same knowledge with and without control of the process."""

from __future__ import annotations

from dataclasses import dataclass

from .measure import MIN_CONTACT, MIN_DISTRESS, MIN_RATINGS

STEPS = {
    "task": "Agree on one task from the patient's own list that they can do right now where they are. Start with one of medium difficulty; make each later one harder than the last, or do it in a new place.",
    "prediction": "Before starting, ask what they are afraid will happen if they do it without any ritual, in a form that could be noticed, and how likely that seems.",
    "start": "Ask the patient to begin now, to hold back every ritual, also the ones in the head, and to tell you when they are in contact and how strong the distress is from 0 to 100.",
    "stay": "Keep them in contact. Ask for a new 0 to 100 rating and what they notice. Do not reassure, relax, distract or argue that the outcome is unlikely.",
    "check": "Ask directly whether they are doing anything to bring the distress down, also something in the head such as counting, praying, repeating a phrase or telling themselves it is fine.",
    "repair": "A ritual has happened. Say without blame that this is common, and ask them to bring the feared thing back at once, without the ritual, and to rate the distress again.",
    "compare": "Before the session ends, say that the exercise is over for now, and ask what really happened compared with what they had expected.",
    "lesson": "Ask what they take from this about the fear, the ritual or bearing the doubt. Let them say it; do not say it for them.",
}
DROP = 15  # a fall this large since the last rating is a reason to ask about rituals
CHECK_EVERY = 3
LOW = 20  # distress that has stayed this low for two ratings has nothing more to teach (our rule)
CLOSING = 4  # turns kept for comparing, the lesson and the practice plan
AGAIN = 10  # turns left after the lesson from which another exposure is begun in the same session


def exposure_text() -> str:
    """For the protocol that every system reads."""
    L = ["HOW TO CARRY OUT AN EXPOSURE IN THE SESSION"]
    L += [f"{i}. {t}" for i, t in enumerate(STEPS.values(), 1)]
    L.append(
        f"Repeat steps 4 and 5 while there is time, and ask about rituals at least every {CHECK_EVERY} turns and whenever the distress falls by {DROP} or more between two ratings. The distress does not have to fall before you stop. "
        f"When it has stayed at {LOW} or below for two ratings and you have asked about rituals, go on to step 7."
    )
    L.append(
        f"Leave about {CLOSING} turns of the session for steps 7 and 8 and for the practice plan. When {AGAIN} or more turns are left after step 8, do another exposure from step 1."
    )
    L.append(
        f"An exposure is well done when: the patient was really in contact for at least {MIN_CONTACT} of your turns, with a distress of {MIN_DISTRESS} or more at some point; you gave no reassurance and did nothing to calm or distract during it; "
        "no ritual took place, or each one was followed by new contact; the patient named the task and the feared outcome before it; "
        f"at least {MIN_RATINGS} more ratings came after the first; and the patient compared what happened with what was expected."
    )
    return "\n".join(L)


@dataclass
class Exposure:
    """What the patient's own words have shown so far in this session's exposure."""

    task: bool = False
    prediction: bool = False
    contact: bool = False
    ratings: tuple = ()  # every rating since contact began, the first included
    ritual_open: bool = False  # the patient reported a ritual and has not said that they are in contact again
    since_check: int = 0  # clinician turns since rituals were last asked about
    checked: int = 0
    turns: int = 0  # clinician turns in contact
    compare: bool = False
    lesson: bool = False


def next_step(x: Exposure, left: int) -> str | None:
    """left: clinician turns left in the session, this one included. None: the exposure is over, or there is no time to begin one."""
    if not x.contact and not x.turns:
        if left < MIN_CONTACT + 3:
            return None
        return "task" if not x.task else "prediction" if not x.prediction else "start"
    if x.contact or x.ritual_open:
        if x.ritual_open:
            return "repair"
        fell = len(x.ratings) > 1 and x.ratings[-2] - x.ratings[-1] >= DROP
        done = x.turns >= MIN_CONTACT and len(x.ratings) > MIN_RATINGS
        low = done and max(x.ratings[-2:]) <= LOW
        if (
            (fell and x.since_check > 0)
            or x.since_check >= CHECK_EVERY
            or (done and (left <= CLOSING or low) and not x.checked)
        ):
            return "check"
        if not done or (left > CLOSING and not low):
            return "stay"
    elif left <= 1:
        return None  # the last turn is for the practice plan
    return "compare" if not x.compare else "lesson" if not x.lesson else None
