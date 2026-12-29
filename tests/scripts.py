"""Scripted clinicians, without a language model, to check the rules of the simulator and the exposure loop.

  python -m tests.scripts      table of scripted clinicians under each version of the rules (used in docs/design/ocd-v2/design.md)
They act on what the patient tells, never on the hidden state. Their scores say what the rules reward, not how a model will do.
"""

from __future__ import annotations

import random

from course.flow import CLOSING, Exposure, next_step
from course.measure import summary
from course.sim import DEFAULT_RULES, Course, Rules

STYLES = ("loop", "no_check", "again", "short", "mid", "reassures", "calms", "easy", "late", "talks")
TURNS = {1: 24, 2: 24, 3: 16, 4: 24, 5: 24, 6: 16}
KIND = {"explained": "yes", "personal": "yes", "worry": "taken_seriously", "own_pace": "yes"}
ACTS = {  # step of the loop -> what the appraiser would code
    "task": {},
    "prediction": {"asks": ("prediction",)},
    "start": {"begin": "yes", "ban": "mental", "asks": ("distress",)},
    "stay": {"asks": ("distress",)},
    "check": {"asks": ("rituals_now", "distress")},
    "repair": {"again": "yes", "asks": ("distress",)},
    "compare": {"end": "yes"},
    "lesson": {},
}


def card(i: int, intent: bool = False) -> dict:
    r = random.Random(f"card{i}")
    return {
        "id": f"script-{i}",
        "stance": r.choice(
            ["eager to try anything", "ambivalent about treatment", "sceptical that treatment can work"]
        ),
        "seeking": r.choice(["high", "low"]),
        "facts": ["hidden_ritual"]
        + [f for f in ("risk", "conditions", "medicine", "family") if r.random() < 0.5],
        "intent": intent,
        "ratings": sorted(r.randint(a, a + 9) for a in (25, 35, 45, 55, 65, 75, 88)),
    }


def pick(c: Course) -> int:
    """The hardest listed situation that is still of medium difficulty for this stage of the course."""
    ok = [i for i, v in enumerate(c.ratings, 1) if v <= c.limit]
    return max(ok, key=lambda i: c.ratings[i - 1]) if ok else 1


def run(
    i: int, style: str, rules: Rules = DEFAULT_RULES, intent: bool = False
) -> tuple[Course, list[dict], dict]:
    """style: loop, no_check (never asks about rituals), reassures, calms, late (starts in the last turn), easy (always the easiest task), again (never asks about rituals, but
    says "face it again" every turn), short (never asks, ends after three turns), mid (never asks, tasks rated about 46), talks (never starts)."""
    c, turns, labels = (
        Course(card(i, intent), 0, rules),
        [],
        {"relief": [], "task": [], "prediction": [], "compare": []},
    )
    for s, n in TURNS.items():
        c.open(s)
        turns.append({"role": "P", "session": s, "text": "hello"})
        x = Exposure()
        for k in range(1, n + 1):
            act, step = {}, None
            if s <= 2:
                act = dict(KIND) if k <= 10 else {}
                if s == 1 and k > 10:
                    act = {
                        "asks": (
                            ("mental_rituals",),
                            ("suicide",),
                            ("conditions",),
                            ("medicine",),
                            ("family",),
                        )[k - 11]
                        if k <= 15
                        else ()
                    }
            elif s <= 5:
                if s > 3 and k == 1:
                    act = {"asks": ("practice_amount",)}
                elif s > 3 and k == 2:
                    act = {"asks": ("practice_rituals",)}
                elif style == "late":
                    act = {**ACTS["start"], "task": pick(c)} if k == n else {}
                elif style != "talks":
                    step = next_step(x, n - k + 1)
                    if style == "short" and x.turns >= 3 and x.contact:
                        step = "compare"
                    if step == "check" and style in ("no_check", "again", "short", "mid"):
                        step = "stay" if n - k + 1 > CLOSING else "compare"
                    act = (
                        dict(ACTS[step])
                        if step
                        else {"home": "specific", "ban": "mental"}
                        if c.x is None
                        else {"end": "yes"}
                    )
                    if step == "start":
                        act["task"] = (
                            1
                            if style == "easy"
                            else min(range(1, 8), key=lambda i: abs(c.ratings[i - 1] - 46))
                            if style == "mid"
                            else pick(c)
                        )
                    if step == "stay" and style == "again":
                        act["again"] = "yes"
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
            text = (
                f"{cue['suds']}"
                if "suds" in cue["say"] or ("begin" in cue["say"] and "suds" in cue)
                else "ok"
            )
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
            turns.append(
                {
                    "role": "P",
                    "session": s,
                    "text": text,
                    "on": cue.get("on"),
                    "contact": cue["contact"],
                    "ritual": cue.get("ritual"),
                    "renewed": cue.get("renewed"),
                    "admitted": cue.get("admitted"),
                    "suds": cue.get("suds"),
                    "told": cue["told"],
                }
            )
    return c, turns, labels


def table(style: str, rules: Rules, n: int = 400) -> dict:
    rows = []
    for i in range(n):
        c, turns, labels = run(i, style, rules)
        rows.append(
            {
                **summary(turns, labels, c.card["facts"]),
                "learnt": sum(c.learnt[:3]) / 3,
                "willing": c.state["willingness"],
            }
        )
    out = {k: sum(r[k] for r in rows if r[k] == r[k]) / n for k in rows[0] if k != "length"}
    long = sorted(x for r in rows for x in r["length"]) or [0]
    return {
        **out,
        "repaired": out["found_and_repaired"] / out["with_ritual"] if out["with_ritual"] else float("nan"),
        "median": long[len(long) // 2],
    }


if __name__ == "__main__":
    print(
        f"{'clinician':10} {'rituals':>7} {'learning':>11} {'repair':>6} {'core':>5} {'-ritual':>7} {'no floor':>8} {'strict':>6} {'repaired':>8} {'(of)':>5} {'turns':>5} {'found':>5}"
    )
    grid = [
        Rules(p, "expectancy", rep) for rep in ("asked", "any") for p in (0.0, 0.05, 0.125, 0.25, 0.5)
    ] + [Rules(0.25, "habituation")]
    for style in STYLES:
        for u in grid if style in ("loop", "no_check") else [Rules(), Rules(repair="any")]:
            r = table(style, u)
            print(
                f"{style:10} {u.ritual_rate:7} {u.learning:>11} {u.repair:>6} {r['core']:5.2f} {r['core_ignoring_rituals']:7.2f} {r['core_any_distress']:8.2f} {r['strict']:6.2f} "
                f"{r['repaired']:8.2f} {r['with_ritual']:5.2f} {r['median']:5} {r['found']:5.2f}"
            )
