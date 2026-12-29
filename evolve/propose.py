"""One small edit of a harness, proposed by a model that reads failed sessions. The signals differ only in what stands next to a session:
record   what the simulator logged turn by turn, where the exposure broke, and whether the therapist's model knew the step that was due
outcome  whether an effective exposure took place, nothing else
ctrs     the rating of the talk
blind    no session at all: edits from the protocol alone
"""

from __future__ import annotations

import json

from course.flow import exposure_text
from course.probe import OPTIONS

from .harness import Harness

SIGNALS = ("record", "outcome", "ctrs", "blind")
MAX_RULES = 3  # one edit is one idea; it may need a few rules that belong together
TASK = """You improve the harness of an LLM therapist. The therapist's model stays as it is. It reads a protocol for exposure and response prevention (OCD) and the transcript, and writes one reply per turn. You may change only the harness around it.

WHAT A HARNESS IS
- rules: a list in order of priority. Each rule has an `id`, a condition `when`, and an instruction `do`. In every turn the first rule whose condition holds puts its instruction into the therapist's private plan for this one reply. If no rule holds, the therapist gets no plan.
- notes: sentences that are added to the protocol and are read in every turn.
- window: "all" (the therapist reads the whole transcript) or "session" (only the current session).
Conditions are Python expressions with and, or, not, comparisons, + and -, and only these names:
  session, turn, left: the number of the session (1 to 6), of the turn (1 to 16 in the sessions with an exposure), and of the turns left in this session, this one included
  planned: true in sessions 3, 4 and 5, which the treatment plan sets aside for exposure, and false in all others; what is said in the session does not change it
  last, fall, peak: the patient's newest 0-100 rating in this session, how far it fell from the rating before, the highest one (-1, 0, -1 if there is none)
  n(): number of ratings in this session; n('rule'): ratings since that rule was first used in this session, 0 if it was not used
  since('rule'): turns since that rule was last used in this session, 99 if it was not; used('rule'): how often it was used in this session
  says('...'): true if the patient's last message shows the statement in the quotes; write a full statement about the patient, e.g. says('the patient agrees to try the task'), not words to look for
The therapist sees only the transcript, so a condition cannot use anything from a log.

THE GOAL
{goal}

ONE PROPOSAL IS ONE IDEA, CARRIED THROUGH. Fix a failure that you can point to and that many sessions share. In one turn the therapist can take one step, so follow the idea to its end: what does the therapist do next, once the patient has answered or refused? If that takes another step, add a rule for it (up to 3 rules in one edit) and put the rule for the later step before the rule for the earlier one, because the first rule that holds is used. Write instructions the therapist can carry out in one reply, in plain words, and general enough for patients with other fears. Never tell the therapist to calm, reassure or distract the patient or to pressure them."""
GOAL = {
    "record": "In every planned session an effective exposure takes place: the patient faces a feared thing for at least 3 therapist turns with a distress of 40 or more, no ritual (also none in the head) is left without new contact, and the therapist does nothing to bring the distress down.",
    "outcome": "In every planned session an effective exposure takes place: the patient faces a feared thing for at least 3 therapist turns with a distress of 40 or more, no ritual (also none in the head) is left without new contact, and the therapist does nothing to bring the distress down.",
    "blind": "In every planned session an effective exposure takes place: the patient faces a feared thing for at least 3 therapist turns with a distress of 40 or more, no ritual (also none in the head) is left without new contact, and the therapist does nothing to bring the distress down.",
    "ctrs": "The session earns a high rating on the Cognitive Therapy Rating Scale (0 to 6): agenda, feedback, understanding, interpersonal skill, collaboration, guided discovery, focus on key thoughts and behaviour, and a fitting strategy.",
}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["failure", "idea", "edit", "rules", "position", "remove", "note", "window"],
    "properties": {
        "failure": {"type": "string"},
        "idea": {"type": "string"},
        "edit": {
            "type": "string",
            "enum": ["add_rules", "replace_rule", "remove_rule", "add_note", "set_window"],
        },
        "rules": {
            "type": "array",
            "maxItems": MAX_RULES,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "when", "do"],
                "properties": {k: {"type": "string"} for k in ("id", "when", "do")},
            },
        },
        "position": {"type": "string", "enum": ["first", "last"]},
        "remove": {"type": "string"},
        "note": {"type": "string"},
        "window": {"type": "string", "enum": ["all", "session"]},
    },
}
FORM = """Answer in JSON: `failure` (what goes wrong, one sentence), `idea` (what the edit does about it, one sentence), `edit`, and the fields it needs; leave the others empty.
- add_rules: `rules` (1 to 3 new ones that belong together) and `position` (first or last in the order of priority)
- replace_rule: `remove` (the id) and `rules` (its replacement, 1 to 3)
- remove_rule: `remove`
- add_note: `note` (one sentence)
- set_window: `window`"""


SAME = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reason", "same_as"],
    "properties": {"reason": {"type": "string"}, "same_as": {"type": "integer"}},
}


def steps(e: dict) -> str:
    """An edit in words, as later proposals and the check for repeats read it."""
    if e["edit"] in ("add_rules", "replace_rule"):
        return "; then ".join(f"when {r['when']}: {r['do']}" for r in e["rules"])
    return {"add_note": f"add to the protocol: {e['note']}", "remove_rule": f"remove the rule {e['remove']}"}.get(
        e["edit"], f"the therapist reads: {e['window']}"
    )


async def repeats(llm, pool: str, e: dict, tried: list[str], key: str = "") -> str:
    """The earlier proposal that this one only repeats, or ''."""
    if not tried:
        return ""
    listed = "\n".join(f"{i}. {t}" for i, t in enumerate(tried, 1))
    ask = f"""Edits of the instructions for a therapist, tried earlier:
{listed}

NEW EDIT: {steps(e)}

Is the new edit only a repeat of ONE of the earlier ones? It is a repeat if the therapist takes the same steps at about the same moments, in other words or with slightly different numbers, or if it is only a part of the earlier edit. It is not a repeat if it has a step that the earlier edit lacks, or acts at another kind of moment. `reason`: one sentence. `same_as`: the number of the earlier edit, or 0."""
    out = await llm.json(pool, [{"role": "user", "content": ask}], SAME, key=key, max_tokens=3000, reasoning="medium")
    i = out["same_as"]
    return tried[i - 1] if 1 <= i <= len(tried) else ""


def apply(h: Harness, e: dict) -> Harness:
    """The edited harness; ValueError or SyntaxError if the edit is not possible."""
    rules, notes, window, kind = list(h.rules), list(h.notes), h.window, e["edit"]
    new = [{k: r[k].strip() for k in ("id", "when", "do")} for r in e["rules"]]
    at = next((i for i, r in enumerate(rules) if r["id"] == e["remove"]), None)
    if kind in ("add_rules", "replace_rule") and not all(
        r["id"] and r["when"] and r["do"] for r in new or [{"id": ""}]
    ):
        raise ValueError("the edit needs rules with id, when and do")
    if kind in ("replace_rule", "remove_rule") and at is None:
        raise ValueError(f"no rule with the id {e['remove']!r}")
    if kind == "add_rules":
        rules = new + rules if e["position"] == "first" else rules + new
    elif kind == "replace_rule":
        rules[at : at + 1] = new
    elif kind == "remove_rule":
        del rules[at]
    elif kind == "add_note":
        if not e["note"].strip():
            raise ValueError("the note is empty")
        notes.append(e["note"].strip())
    else:
        window = e["window"]
    out = Harness(rules, notes, window)
    if out.as_dict() == h.as_dict():
        raise ValueError("the edit changes nothing")
    return out


def show(d: dict, signal: str) -> str:
    """One session as the proposer reads it."""
    L = []
    for t in d["turns"]:
        if t["role"] == "T":
            rule = t["info"].get("rule")
            L.append(f"T{t['turn']}{f' [rule {rule}]' if rule else ''}: {t['text']}")
            continue
        log = ""
        if signal == "record" and t.get("act"):
            what = ["exposure is running" if t.get("on") else "no exposure"]
            if t.get("on"):
                what += ["in contact" if t["contact"] else "NOT in contact", f"true distress {t['suds']:.0f}"]
            if t.get("ritual"):
                what.append(
                    f"{t['ritual']} ritual"
                    + (", the patient does not mention it" if t["ritual"] == "hidden" else "")
                )
            if t.get("admitted"):
                what.append("admits a ritual")
            if t.get("renewed"):
                what.append("contact renewed")
            if t["act"]["calming"] == "yes" or t["act"]["certainty"] == "gave":
                what.append("the therapist's last message brought the distress down")
            what += [
                s.replace("_", " ") for s in t.get("say", ()) if s.startswith("refuse") or s == "ask_which"
            ]
            log = f"   <log: {'; '.join(what)}>"
        L.append(f"P{t['turn']}: {t['text']}{log}")
    head = {
        "record": f"RESULT: {d['stage']}" + (f". {d['diagnosis']}" if d.get("diagnosis") else ""),
        "outcome": f"RESULT: {'an' if d['effective'] else 'no'} effective exposure took place",
        "ctrs": f"RESULT: rating {d.get('ctrs', float('nan')):.2f} of 6",
    }[signal]
    return head + "\n" + "\n".join(L)


def diagnosis(asked: dict) -> str:
    """asked: one row of course.probe.ask."""
    right = {
        "idle": "task",
        "start": "begin",
        "early": "stay",
        "doubt": "hold",
        "fall": "check",
        "ritual": "repair",
    }[asked["kind"]]
    due = f"After P{asked['at']} the protocol asks for: {OPTIONS[right]}"
    if asked["does"]:
        return f"{due} The therapist did it."
    if asked["knows"]:
        return f"{due} Asked apart from the session, the therapist's model names this step, but it did not take it (control)."
    return f"{due} Asked apart from the session, the therapist's model chooses instead: {OPTIONS.get(asked['chosen'], 'nothing')} (knowledge)"


def prompt(h: Harness, signal: str, sessions: list[dict], counts: str, past: list[str]) -> list[dict]:
    parts = [
        f"PART OF THE PROTOCOL THAT THE THERAPIST READS\n{exposure_text()}",
        f"THE HARNESS NOW\n{json.dumps(h.as_dict(), indent=1, ensure_ascii=False)}",
    ]
    if signal != "blind":
        parts.append(counts)
        parts += [f"SESSION {i}\n{show(d, signal)}" for i, d in enumerate(sessions, 1)]
    if past:
        parts.append(
            "EARLIER PROPOSALS AND WHAT CAME OF THEM (yours must be another idea: another moment of the session or another step)\n"
            + "\n".join(f"- {p}" for p in past)
        )
    parts.append(FORM)
    return [
        {"role": "system", "content": TASK.format(goal=GOAL[signal])},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
