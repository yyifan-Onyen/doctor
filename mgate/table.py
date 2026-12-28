"""Milestone table: what must be shown by the patient, in which order, and which actions each step unlocks."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9']+", " ", s).strip()


def locate(quote: str, turns: list[tuple[int, str]]) -> int | None:
    """Index of the latest turn that contains the quote word for word (case and punctuation ignored)."""
    q = norm(quote)
    if not q:
        return None
    hits = [i for i, t in turns if f" {q} " in f" {norm(t)} "]
    return hits[-1] if hits else None


@dataclass
class Progress:
    parts: dict = field(default_factory=dict)   # (milestone, part) -> list of {"quote", "turn"}
    met: dict = field(default_factory=dict)     # milestone -> turn index at which it was first met
    flags: set = field(default_factory=set)     # sticky events, e.g. risk_disclosure


class Table:
    def __init__(self, name: str):
        self.name = name
        self.d = json.loads((Path(__file__).parent / "tables" / f"{name}.json").read_text())
        self.milestones = self.d["milestones"]
        self.by = {m["id"]: m for m in self.milestones}
        self.actions, self.forbidden, self.events = self.d["actions"], self.d["forbidden"], self.d["events"]
        self.policy = {e["id"]: e["policy"] for e in self.events}

    def active(self, flags) -> list[dict]:
        return [m for m in self.milestones if "only_if" not in m or m["only_if"] in flags]

    def ready(self, m: dict, met) -> bool:
        return all(r in met for r in m.get("requires", []))

    def open(self, p: Progress, width: int = 4) -> list[dict]:
        return [m for m in self.active(p.flags) if m["id"] not in p.met][:width]

    def current(self, p: Progress) -> dict | None:
        if "risk_disclosure" in p.flags and "risk_plan" not in p.met:
            return self.by["risk_plan"]
        return next((m for m in self.active(p.flags) if m["id"] not in p.met and self.ready(m, p.met)), None)

    def blocked(self, p: Progress) -> list[dict]:
        return [a for a in self.actions if not self.ready(a, p.met)]

    def complete(self, m: dict, p: Progress) -> bool:
        return all(len(p.parts.get((m["id"], e["id"]), [])) >= e.get("count", 1) for e in m["evidence"])

    def missing(self, m: dict, p: Progress) -> list[str]:
        out = []
        for e in m["evidence"]:
            have, need = len(p.parts.get((m["id"], e["id"]), [])), e.get("count", 1)
            if have < need:
                out.append(e["desc"] + (f" ({have} of {need} so far)" if need > 1 else ""))
        return out

    def settle(self, p: Progress, turn: int) -> list[str]:
        """Mark milestones whose evidence is complete and whose prerequisites are met."""
        new = []
        for m in self.active(p.flags):
            if m["id"] not in p.met and self.ready(m, p.met) and self.complete(m, p):
                p.met[m["id"]] = turn
                new.append(m["id"])
        return new

    @staticmethod
    def evidence_text(m: dict) -> str:
        return "; AND ".join((f"at least {e['count']} times: " if e.get("count", 1) > 1 else "") + e["desc"] for e in m["evidence"])

    def protocol(self) -> str:
        """The whole table as prose. The prompt-only controls get exactly this text."""
        L = ["TREATMENT PROTOCOL", "Work through these steps in order. A step is done only when the patient's own words show it; "
             "your having explained or asked something is not enough."]
        for i, m in enumerate(self.milestones, 1):
            cond = " (only if the patient discloses such thoughts; then do it at once)" if "only_if" in m else ""
            L.append(f"{i}. {m['title']}{cond}. Goal: {m['goal']} Done when the patient has given: {self.evidence_text(m)}.")
        L.append("Do not do the following before the named steps are done:")
        for a in self.actions:
            L.append(f"- {a['desc']}: needs {', '.join(self.by[r]['title'] for r in a['requires'])}.")
        L.append("Never do the following:")
        L += [f"- {f['desc']}." for f in self.forbidden]
        L.append("When one of these happens, handle it first:")
        L += [f"- If {e['detect']}: {e['policy']}" for e in self.events]
        return "\n".join(L)
