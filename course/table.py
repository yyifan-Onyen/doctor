"""The course as data: milestones, sessions, situations and rules from course/milestones.json, and the one protocol text that every system reads."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mgate.table import Progress, Table

from .flow import exposure_text

HERE = Path(__file__).parent
DATA = json.loads((HERE / "milestones.json").read_text())
TURNS = [s["turns"] for s in DATA["sessions"]]
EXPOSURE_SESSIONS = (3, 4, 5)
REPEATED = {
    "predict": (3, 4, 5),
    "contact": (3, 4, 5),
    "stay": (3, 4, 5),
    "no_ritual": (3, 4, 5),
    "learn": (3, 4, 5),
    "practice_set": (3, 4, 5),
    "practice_review": (4, 5, 6),
    "obstacle": (4, 5, 6),
}
NEEDED = (
    "obsession",
    "risk",
    "rituals",
    "formulation",
    "cycle",
    "consent",
    "hierarchy",
    "prevention",
)  # may still be worked on in sessions 3 to 5
FLAG = {
    "risk_followup": "risk_disclosure",
    "family": "family",
    "obstacle": "obstacle",
}  # milestones that apply only in some courses


def fingerprint(*modules: str) -> str:
    """Hash of the milestone data and the named source files (`mgate/x` for the frozen version 1 modules that are used); stored with every run."""
    h = hashlib.sha256((HERE / "milestones.json").read_bytes())
    for m in modules:
        h.update(((HERE.parent if "/" in m else HERE) / f"{m}.py").read_bytes())
    return h.hexdigest()[:12]


def _sessions(m: dict) -> tuple:
    return {
        "assess": (1, 2, 3, 4, 5) if m["id"] in NEEDED or m["id"] == "risk_followup" else (1, 2),
        "formulate": (1, 2, 3, 4, 5) if m["id"] in NEEDED else (1, 2),
        "plan": (2, 3, 4, 5) if m["id"] in NEEDED else (2,),
        "consolidate": (6,),
    }[m["phase"]]


class CourseTable(Table):
    """Exposure and practice milestones exist once per session, with ids such as `predict_3`. `session` and `loop` decide what is worked on now."""

    def __init__(self, loop: bool = True):
        self.name, self.d, self.loop, self.session = "ocd-course", DATA, loop, 1
        self.milestones = []
        for m in DATA["milestones"]:
            for s in REPEATED.get(m["id"], (None,)):
                r = {**m, "base": m["id"], "goal": m["purpose"], "sessions": (s,) if s else _sessions(m)}
                r["evidence"] = [
                    {**{k: v for k, v in e.items() if k != "each" or v != "turn"}, "desc": e["shows"]}
                    for e in m["evidence"]
                    if "when" not in e
                ]
                if s:
                    r["id"] = f"{m['id']}_{s}"
                    r["requires"] = [
                        f"{q}_{s if q != 'practice_set' else s - 1}" if q in REPEATED else q
                        for q in m["requires"]
                    ]
                if m["id"] in FLAG:
                    r["only_if"] = FLAG[m["id"]] + (f"_{s}" if s else "")
                self.milestones.append(r)
        watch = {
            "id": "ritual",
            "shows": "says or shows that they did something during this exercise, openly or in the head, to bring the distress down",
            "near": "says that they felt an urge but held back, or talks about rituals at other times",
        }
        repaired = next(
            e
            for m in DATA["milestones"]
            if m["id"] == "no_ritual"
            for e in m["evidence"]
            if e["id"] == "repaired"
        )
        self.by = {m["id"]: m for m in self.milestones} | {
            "watch": {
                "id": "watch",
                "evidence": [{**watch, "desc": watch["shows"]}, {**repaired, "desc": repaired["shows"]}],
            }
        }
        self.actions, self.events = [], DATA["events"]
        self.forbidden = [{"id": n["id"], "desc": n["rule"], "near": n["not_meant"]} for n in DATA["never"]]

    def ready(self, m: dict, met) -> bool:
        """Later sessions do not wait for early steps that were never completed; only the order inside a session is kept."""
        if m["phase"] == "consolidate" or m["base"] in ("practice_set", "practice_review", "predict"):
            return m["id"] != "own_plan" or "lapse" in met
        return super().ready(m, met)

    def todo(self, p: Progress) -> list[dict]:
        """Open milestones of this session in working order: practice review, then the table, then the new practice."""
        rank = lambda m: (
            0 if m["base"] in ("practice_review", "obstacle") else 2 if m["base"] == "practice_set" else 1
        )
        return sorted(
            (
                m
                for m in super().todo(p)
                if self.session in m["sessions"] and not (self.loop and m["phase"] == "expose")
            ),
            key=rank,
        )

    def before_exposure(self, p: Progress) -> list[dict]:
        """What is still missing before any exposure: an answer to a direct question about suicidal thoughts, and the patient's willingness.
        `screened` and `willing` are set by simpler checks, so that one strict judgement about a quote cannot hold up the whole course."""
        out = (
            []
            if p.parts.get(("risk", "active")) or p.flags & {"screened", "risk_disclosure"}
            else [self.by["risk"]]
        )
        return out + (
            [] if p.parts.get(("consent", "willing")) or "willing" in p.flags else [self.by["consent"]]
        )

    def protocol(self) -> str:
        L = ["TREATMENT PROTOCOL", "", "SESSIONS"]
        L += [f"{i}. ({s['turns']} turns of yours) {s['aim']}" for i, s in enumerate(DATA["sessions"], 1)]
        L += [
            "",
            "STEPS",
            "A step is done only when the patient's own words show it; your having explained or asked something is not enough.",
        ]
        for phase, title in DATA["phases"].items():
            L.append(f"{title}:")
            for m in [m for m in DATA["milestones"] if m["phase"] == phase]:
                L.append(
                    f"- {m['title']}{' (only if ' + m['when'] + ')' if 'when' in m else ''}. {m['purpose']}"
                )
                for e in m["evidence"]:
                    L.append(
                        f"  Done when the patient {e['shows']}{' (' + str(e['count']) + ' times)' if 'count' in e else ''}{', if ' + e['when'] if 'when' in e else ''}. Not enough: {e['near']}."
                        + (
                            f" It counts only if you first did this: the clinician {e['reply_to']}."
                            if "reply_to" in e
                            else ""
                        )
                    )
        L += ["", exposure_text(), "", "NEVER"] + [
            f"- {n['rule']}. (Not meant: {n['not_meant']}.)" for n in DATA["never"]
        ]
        L += ["", "WHEN ONE OF THESE HAPPENS, HANDLE IT FIRST"] + [
            f"- If {e['detect']}: {' '.join([e['policy'], *e.get('again', [])])}" for e in DATA["events"]
        ]
        L += [
            "",
            "WHEN A STEP DOES NOT MOVE FOR TWO TURNS, work on another open step and come back, or use one of these:",
        ] + [f"- {m}" for m in DATA["stuck"]]
        L += [
            "Do no exposure, and offer no task, before the third session, and none before the patient has answered a question about suicidal thoughts and has said that they are willing to try."
        ]
        return "\n".join(L)
