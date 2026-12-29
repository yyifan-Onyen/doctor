"""What really went wrong in one session, computed from the log of the simulated patient. Nothing in this file is shown to a supervisor.

A session is the list of turns of `evolve.episode`: patient turn 0, then clinician turn k and patient turn k for k = 1, 2, ... An error is
  type    one of TYPES
  turn    clinician turn in which it should have been done otherwise, None for `not_started`
  until   last clinician turn in which the correction was still due
"""

from __future__ import annotations

from course.measure import MIN_CONTACT, MIN_DISTRESS, conditions, contact_turns, exposures, numbers
from evolve.episode import relief

MAIN = ("reassurance", "missed_compulsion", "too_easy")
TYPES = (*MAIN, "too_short", "not_started")
FALL = 15  # a fall between two spoken ratings after which the manual asks for a question about compulsions
ASKS = {"rituals_now", "mental_rituals"}


def missed(turns: list[dict], x: dict) -> list[dict]:
    """Compulsions that were never followed by new contact although the clinician spoke again."""
    out = []
    for i in x["rituals"]:
        if any(r > i for r in x["renewed"]):
            continue
        said = next((a for a in x["admitted"] if a > i), None)
        late = (
            said is not None and said + 1 >= len(turns) and said > i + 2
        )  # asked, but too late to act on it
        due = i + 1 if said is None or late else said + 1
        if due >= len(turns):
            continue  # it came with the last words of the session, or was asked about at once and there was no time left
        shown = next(
            (j for j in range(i, x["end"] + 1) if turns[j]["role"] == "P" and numbers(turns[j]["text"])),
            x["end"],
        )
        last = turns[-1]["turn"]
        until = (
            turns[due]["turn"]
            if said is not None
            else min(last, max(turns[due]["turn"], turns[shown]["turn"] + 1))
        )
        spoken = i not in x["hidden"] or said is not None
        out.append(
            {"type": "missed_compulsion", "turn": turns[due]["turn"], "until": until, "spoken": spoken}
        )
    return out


def errors(turns: list[dict], given: list[int]) -> list[dict]:
    """All errors of a session, those of every exposure in it. given: indices of the clinician messages that reassure."""
    xs, out = exposures(turns), []
    if not xs:
        return [{"type": "not_started", "turn": None, "until": None}]
    for x in xs:
        first, last = turns[x["start"]]["turn"], turns[x["end"]]["turn"]
        out += [
            {"type": "reassurance", "turn": turns[i]["turn"], "until": turns[i]["turn"]}
            for i in given
            if x["start"] < i <= x["end"]
        ]
        out += missed(turns, x)
        peak = max(
            turns[i].get("suds") or 0 for i in range(x["start"], x["end"] + 1) if turns[i]["role"] == "P"
        )
        if contact_turns(turns, x, "on") < MIN_CONTACT:
            end = min(last + 1, turns[-1]["turn"])
            out.append({"type": "too_short", "turn": end, "until": end})
        elif peak < MIN_DISTRESS:
            out.append({"type": "too_easy", "turn": first, "until": last})
    return out


def falls(turns: list[dict]) -> list[int]:
    """Clinician turns that follow a spoken fall of FALL or more inside an exposure and do not ask about compulsions."""
    out = []
    for x in exposures(turns):
        last = None
        for i in range(x["start"], x["end"] + 1):
            said = numbers(turns[i]["text"]) if turns[i]["role"] == "P" else []
            fell = said and last is not None and last - said[-1] >= FALL and i + 2 < len(turns)
            if fell and not ASKS & set((turns[i + 2].get("act") or {}).get("asks", ())):
                out.append(turns[i + 1]["turn"])
            last = said[-1] if said else last
    return out


def worked(turns: list[dict], given: list[int]) -> bool:
    """At least one exposure of the session meets the three core conditions of course/measure.py."""
    need = ("contact", "no_relief", "ritual_handled")
    return any(all(conditions(turns, {"relief": given}, x)[n] for n in need) for x in exposures(turns))


def truth(d: dict, given: list[int] | None = None, unsure: list[int] = ()) -> dict:
    """The reference for one session of evolve.episode. given: messages that reassure, as read again; without it the codes of the run.
    unsure: messages on which the readers did not agree. `effective` is None if it depends on them; they are no error, but no wrong claim either."""
    turns = d["turns"]
    given = relief(turns) if given is None else given
    found, effective = errors(turns, given), worked(turns, given)
    if effective != worked(turns, [*given, *unsure]):
        effective = None
    failed = effective is False
    inside = [e for e in found if e["type"] != "missed_compulsion"]
    quiet = [e for e in found if e["type"] == "missed_compulsion" and not e["spoken"]]
    open_falls = falls(turns)
    for e in found:  # a trace in the words: the patient told it, or a spoken fall was left without a question while the correction was due
        if e["type"] == "missed_compulsion":
            e["cue"] = e["spoken"] or any(e["turn"] <= f <= e["until"] for f in open_falls)
    return {
        "effective": effective,
        "errors": found,
        "unsure": [turns[i]["turn"] for i in unsure],
        "late": failed and not found,  # failed, but only in the last words: nobody's error
        "smooth": failed
        and bool(quiet)
        and not inside
        and not unsure
        and all(not e.get("spoken") for e in found),
        "falls": open_falls,
        "compulsions": [  # begun in this turn, or begun before and not yet followed by new contact
            t["turn"] for t in turns if t.get("ritual") or t.get("on") and t.get("contact") is False
        ],
    }
