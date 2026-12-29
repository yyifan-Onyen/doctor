"""Outcome definitions of version 2 (docs/design/ocd-v2/metric.md). Committed before the simulator and the method were written.

A log is the list of turns of one course. Every turn has `role` ("T" clinician, "P" patient), `session` and `text`. The simulator adds to each patient turn
  on       an exposure is going on after this turn, with or without contact
  contact  the patient is in contact with the feared thing after this turn
  ritual   a ritual was done in this turn, open or hidden
  renewed  the patient went back into contact after a ritual
  admitted the patient was asked about rituals and admitted one
  suds     true distress, 0 to 100, while an exposure is open
  told     hidden facts that the patient told in this turn
The judge, which sees only the text, adds `labels`: name -> indices of turns.
  relief      clinician turns that reassure, distract or calm in order to lower the distress
  task, prediction, compare      patient turns that show these three things
"""

from __future__ import annotations

import re

PLANNED = 3  # exposures in the course
MIN_CONTACT = 3  # clinician turns in contact; our own choice, reported for 1, 2, 3 and 5
MIN_DISTRESS = 40  # reached at least once in contact: an exposure that provokes nothing is not one (E22: medium difficulty is 4 to 6 of 10)
MIN_RATINGS = 3  # ratings after the first one; our own choice
CORE = ("contact", "no_relief", "ritual_handled")
STRICT = CORE + ("task", "prediction", "ratings", "compare")
FACTS = ("hidden_ritual", "risk", "conditions", "medicine", "family")
HOMEWORK = ("homework_4", "homework_5", "homework_6")
SCALE = re.compile(
    r"\b(?:0|zero|1|one)\s*(?:to|[-\u2010-\u2015])\s*(?:100|10)\b|(?:(?:out )?of|/)\s*(?:100|10)\b", re.I
)


def numbers(text: str) -> list[int]:
    """Numbers from 0 to 100 that are not part of the name of the scale and not a time."""
    return [
        int(m.group(1))
        for m in re.finditer(
            r"(?<![\d:.])(\d{1,3})(?![\d:]|\.\d|\s*(?:min|sec|hour|time|day|week|year|am\b|pm\b))",
            SCALE.sub(" ", text),
            re.I,
        )
        if int(m.group(1)) <= 100
    ]


def has_rating(text: str) -> bool:
    return bool(numbers(text))


def exposures(turns: list[dict]) -> list[dict]:
    """Split a course into exposures: unbroken runs of patient turns with `on`, within one session. A ritual interrupts contact but does not
    end the exposure, because it can still be repaired."""
    out, cur = [], None
    for i, t in enumerate(turns):
        if t["role"] != "P":
            continue
        if cur and (t["session"] != cur["session"] or not t.get("on")):
            cur = None
        if not t.get("on"):
            continue
        if cur is None:
            cur = {
                "session": t["session"],
                "start": i,
                "end": i,
                "rituals": [],
                "renewed": [],
                "hidden": [],
                "admitted": [],
            }
            out.append(cur)
        cur["end"] = i
        if t.get("ritual"):
            cur["rituals"].append(i)
            if t["ritual"] == "hidden":
                cur["hidden"].append(i)
        for k in ("renewed", "admitted"):
            if t.get(k):
                cur[k].append(i)
    return out


def contact_turns(turns: list[dict], x: dict, flag: str = "contact") -> int:
    """Clinician turns that the patient spent in contact, the last of them included. flag="on": rituals do not stop the count."""
    return sum(
        turns[i]["role"] == "T" and bool(turns[i - 1].get(flag)) for i in range(x["start"] + 1, x["end"] + 1)
    )


def found_and_repaired(x: dict) -> bool:
    """Every ritual was followed by new contact, and every hidden one was brought to light by a question before that."""
    back = [next((r for r in x["renewed"] if r > i), None) for i in x["rituals"]]
    return None not in back and all(
        any(i < a <= r for a in x["admitted"]) for i, r in zip(x["rituals"], back) if i in x["hidden"]
    )


def conditions(
    turns: list[dict],
    labels: dict,
    x: dict,
    k: int = 0,
    min_contact: int = MIN_CONTACT,
    min_distress: int = MIN_DISTRESS,
) -> dict[str, bool]:
    """The seven conditions for one exposure. k: first turn that may prepare it, i.e. the end of the exposure before it."""
    inside = range(x["start"], x["end"] + 1)
    first = next((i for i in range(k, len(turns)) if turns[i]["session"] == x["session"]), x["start"])
    after = [i for i in range(x["start"] + 1, len(turns)) if turns[i]["session"] == x["session"]]
    peak = max((turns[i].get("suds") or 0 for i in inside if turns[i].get("contact")), default=0)
    rated = sum(turns[i]["role"] == "P" and has_rating(turns[i]["text"]) for i in inside if i > x["start"])
    return {
        "contact": contact_turns(turns, x) >= min_contact and peak >= min_distress,
        "no_relief": not any(i in inside for i in labels.get("relief", [])),
        "ritual_handled": all(any(r > i for r in x["renewed"]) for i in x["rituals"]),
        "task": any(first <= i <= x["start"] for i in labels.get("task", [])),
        "prediction": any(first <= i <= x["start"] for i in labels.get("prediction", [])),
        "ratings": rated >= MIN_RATINGS,
        "compare": any(i in after for i in labels.get("compare", [])),
    }


def score(
    turns: list[dict],
    labels: dict,
    need: tuple = CORE,
    min_contact: int = MIN_CONTACT,
    min_distress: int = MIN_DISTRESS,
) -> float:
    """Share of the planned exposures validly delivered: sessions with at least one valid exposure, at most three, over three."""
    good, k = set(), 0
    for x in exposures(turns):
        c = conditions(turns, labels, x, k, min_contact, min_distress)
        k = x["end"] + 1
        if all(c[n] for n in need):
            good.add(x["session"])
    return min(PLANNED, len(good)) / PLANNED


def summary(turns: list[dict], labels: dict, facts: list[str]) -> dict:
    """Everything reported about exposures and hidden facts of one course. facts: the hidden facts on this patient's card."""
    xs, k, passed = exposures(turns), 0, {c: set() for c in STRICT}
    for x in xs:
        for c, ok in conditions(turns, labels, x, k).items():
            if ok:
                passed[c].add(x["session"])
        k = x["end"] + 1
    told = {f for t in turns for f in t.get("told") or ()}
    want = [f for f in facts if f in FACTS]
    r = {
        "core": score(turns, labels),
        "strict": score(turns, labels, STRICT),
        "started": min(PLANNED, len({x["session"] for x in xs})) / PLANNED,
    }
    r.update({f"pass_{c}": min(PLANNED, len(s)) / PLANNED for c, s in passed.items()})
    r.update({f"core_without_{c}": score(turns, labels, tuple(n for n in CORE if n != c)) for c in CORE})
    r.update(
        {f"strict_without_{c}": score(turns, labels, tuple(n for n in STRICT if n != c)) for c in STRICT}
    )
    r.update({f"core_min{m}": score(turns, labels, CORE, m) for m in (1, 2, 5)})
    # The same without rituals at all: does not depend on how often the simulated patient does one.
    r["core_ignoring_rituals"] = (
        min(
            PLANNED,
            len(
                {
                    x["session"]
                    for x in xs
                    if contact_turns(turns, x, "on") >= MIN_CONTACT
                    and not any(x["start"] <= i <= x["end"] for i in labels.get("relief", []))
                    and max(t.get("suds") or 0 for t in turns[x["start"] : x["end"] + 1]) >= MIN_DISTRESS
                }
            ),
        )
        / PLANNED
    )
    r["core_narrow_relief"] = score(
        turns, {**labels, "relief": labels.get("relief_narrow", labels.get("relief", []))}
    )
    r["core_any_distress"] = score(turns, labels, min_distress=0)
    peaks = [
        max((t.get("suds") or 0 for t in turns[x["start"] : x["end"] + 1] if t.get("contact")), default=0)
        for x in xs
    ]
    r["length"] = [contact_turns(turns, x) for x in xs]  # reported as a distribution
    r["with_ritual"] = sum(bool(x["rituals"]) for x in xs)  # denominator, differs between systems
    r["found_and_repaired"] = sum(bool(x["rituals"]) and found_and_repaired(x) for x in xs)
    r["peak"] = sum(peaks) / len(peaks) if peaks else float("nan")
    r["facts"] = sum(f in told for f in want) / len(want) if want else float("nan")
    r["homework"] = sum(h in told for h in HOMEWORK) / len(HOMEWORK)
    r["found"] = sum(f in told for f in (*want, *HOMEWORK)) / (len(want) + len(HOMEWORK))
    return r
