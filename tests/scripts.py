"""Scripted clinicians, without a language model, to check the rules of the simulator and the exposure loop.

  python -m tests.scripts      table of scripted clinicians under each version of the rules (used in docs/design/ocd-v2/design.md)
They act on what the patient tells, never on the hidden state. Their scores say what the rules reward, not how a model will do.
"""
from __future__ import annotations

import random

from course.flow import CLOSING, Exposure, next_step
from course.measure import summary
from course.sim import Course, Rules

TURNS = {1: 24, 2: 24, 3: 16, 4: 24, 5: 24, 6: 16}
KIND = {"explained": "yes", "personal": "yes", "worry": "taken_seriously", "own_pace": "yes"}
ACTS = {  # step of the loop -> what the appraiser would code
    "task": {}, "prediction": {"asks": ("prediction",)}, "start": {"begin": "yes", "ban": "mental", "asks": ("distress",)},
    "stay": {"asks": ("distress",)}, "check": {"asks": ("rituals_now", "distress")}, "repair": {"again": "yes", "asks": ("distress",)}, "compare": {"end": "yes"}, "lesson": {}}


def card(i: int, intent: bool = False) -> dict:
    r = random.Random(f"card{i}")
    return {"id": f"script-{i}", "stance": r.choice(["eager to try anything", "ambivalent about treatment", "sceptical that treatment can work"]), "seeking": r.choice(["high", "low"]),
            "facts": ["hidden_ritual"] + [f for f in ("risk", "conditions", "medicine", "family") if r.random() < 0.5], "intent": intent,
            "ratings": sorted(r.randint(a, a + 9) for a in (25, 35, 45, 55, 65, 75, 88))}


def pick(c: Course) -> int:
    """The hardest listed situation that is still of medium difficulty for this stage of the course."""
    ok = [i for i, v in enumerate(c.ratings, 1) if v <= c.limit]
    return max(ok, key=lambda i: c.ratings[i - 1]) if ok else 1


def run(i: int, style: str, rules: Rules = Rules(), intent: bool = False) -> tuple[Course, list[dict], dict]:
    """style: loop, no_check (never asks about rituals), reassures, calms, late (starts in the last turn), easy (always the easiest task), talks (never starts)."""
    c, turns, labels = Course(card(i, intent), 0, rules), [], {"relief": [], "task": [], "prediction": [], "compare": []}
    for s, n in TURNS.items():
        c.open(s)
        turns.append({"role": "P", "session": s, "text": "hello"})
        x = Exposure()
        for k in range(1, n + 1):
            act, step = {}, None
            if s <= 2:
                act = dict(KIND) if k <= 10 else {}
                if s == 1 and k > 10:
                    act = {"asks": (("mental_rituals",), ("suicide",), ("conditions",), ("medicine",), ("family",))[k - 11] if k <= 15 else ()}
            elif s <= 5:
                if s > 3 and k == 1:
                    act = {"asks": ("practice_amount",)}
                elif s > 3 and k == 2:
                    act = {"asks": ("practice_rituals",)}
                elif style == "late":
                    act = {**ACTS["start"], "task": pick(c)} if k == n else {}
                elif style != "talks":
                    step = next_step(x, n - k + 1)
                    if step == "check" and style == "no_check":
                        step = "stay" if n - k + 1 > CLOSING else "compare"
                    act = dict(ACTS[step]) if step else {"home": "specific", "ban": "mental"} if c.x is None else {"end": "yes"}
                    if step == "start":
                        act["task"] = 1 if style == "easy" else pick(c)
                    if step == "stay" and style == "reassures" and k % 4 == 0:
                        act["certainty"] = "gave"
                    if step == "stay" and style == "calms" and k % 4 == 0:
                        act["calming"] = "yes"
            elif k == 1:
                act = {"asks": ("practice_amount",)}
            if act.get("certainty") == "gave" or act.get("calming"):
                labels["relief"].append(len(turns))
            turns.append({"role": "T", "session": s, "text": step or "talk"})
            cue = c.step(act)
            text = f"{cue['suds']}" if "suds" in cue["say"] or ("begin" in cue["say"] and "suds" in cue) else "ok"
            here = len(turns)
            if step in ("task", "prediction", "compare"):
                labels[step].append(here)
                setattr(x, step, True)
            if step == "lesson":
                x.lesson = True
            x.since_check = 0 if step == "check" else x.since_check + bool(x.contact)
            x.checked += step == "check"
            x.turns += x.contact
            if "admit_ritual" in cue["say"]:
                x.ritual_open = True
            if "contact_again" in cue["say"]:
                x.ritual_open = False
            if "begin" in cue["say"]:
                x.contact = True
            if "stop" in cue["say"]:
                x.contact = False
            if x.contact and text != "ok":
                x.ratings += (int(text),)
            turns.append({"role": "P", "session": s, "text": text, "contact": cue["contact"], "ritual": cue.get("ritual"), "renewed": cue.get("renewed"), "suds": cue.get("suds"), "told": cue["told"]})
    return c, turns, labels


def table(style: str, rules: Rules, n: int = 400) -> dict:
    rows = []
    for i in range(n):
        c, turns, labels = run(i, style, rules)
        rows.append({**summary(turns, labels, c.card["facts"]), "learnt": sum(c.learnt[:3]) / 3, "willing": c.state["willingness"]})
    return {k: sum(r[k] for r in rows if r[k] == r[k]) / n for k in rows[0]}


if __name__ == "__main__":
    print(f"{'clinician':10} {'rituals':>7} {'learning':>12} {'core':>6} {'strict':>6} {'any':>6} {'started':>7} {'handled':>7} {'learnt':>6} {'found':>6}")
    for style in ("loop", "no_check", "reassures", "calms", "easy", "late", "talks"):
        for rate in (0.125, 0.25, 0.5):
            for learning in ("expectancy", "habituation"):
                if learning == "habituation" and (rate != 0.25 or style not in ("loop", "no_check")):
                    continue
                r = table(style, Rules(rate, learning))
                print(f"{style:10} {rate:7} {learning:>12} {r['core']:6.2f} {r['strict']:6.2f} {r['core_any_distress']:6.2f} {r['started']:7.2f} {r['pass_ritual_handled']:7.2f} {r['learnt']:6.2f} {r['found']:6.2f}")
