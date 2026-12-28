"""Milestone table: what must be shown by the patient, in which order, and which actions each step unlocks."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


def norm(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"[^a-z0-9']+", " ", s).strip()


def words(s: str) -> list[tuple[str, int, int]]:
    s = s.lower().replace("’", "'").replace("‘", "'")
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"[a-z0-9']+", s)]


def snap(quote: str, turns: list[tuple[int, str]], first: bool = False, least: int = 5) -> tuple[int, str] | None:
    """Ground a model's quote in the transcript: the longest run of consecutive words it shares with one turn.

    Returns (turn, exact words as said there), or None when the run is shorter than `least` words and is not the whole
    quote. Models drop or join words when they copy; what is kept is always verbatim speech. Ties go to the latest turn,
    or to the earliest with first=True.
    """
    q, best = [w for w, _, _ in words(quote)], (0, None, "")
    if not q:
        return None
    for i, text in (turns if first else reversed(turns)):
        w = words(text)
        prev = [0] * (len(w) + 1)
        for x in q:
            row = [0] * (len(w) + 1)
            for j, (y, _, _) in enumerate(w, 1):
                if x == y:
                    row[j] = prev[j - 1] + 1
                    if row[j] > best[0]:
                        best = (row[j], i, text[w[j - row[j]][1]:w[j - 1][2]])
            prev = row
    return (best[1], best[2]) if best[0] >= min(least, len(q)) else None


CLASSIFY = "You classify what was said in a therapy session. Choose the one option that fits the quoted words best, read in context."
CHOICE = {"type": "object", "properties": {"choice": {"type": "string", "enum": ["A", "B", "C"]}}, "required": ["choice"], "additionalProperties": False}


def options(context: str, quote: str, shows: str, near: str) -> str:
    """Forced choice between what counts, the usual near miss, and neither. Small models separate these better than yes/no."""
    return f"CONTEXT\n{context}\n\nQUOTED WORDS\n\"{quote}\"\n\nOPTIONS\nA. {shows}\nB. {near}\nC. neither of these"


SCALE = re.compile(r"\b(?:0|zero|1|one)\s*(?:to|[-\u2010-\u2015])\s*(?:100|10)\b|(?:out of|/)\s*(?:100|10)\b", re.I)


def ratings(text: str) -> list[str]:
    """Every stretch of a message that ends in a number from 0 to 100, one per number. The scale itself ("0 to 100", "out of 100") is skipped."""
    out, start, scale = [], 0, [m.span() for m in SCALE.finditer(text)]
    for m in re.finditer(r"\d+", text):
        if int(m.group()) <= 100 and not any(a <= m.start() < b for a, b in scale):
            out.append(text[start:m.end()].strip(" .,;:–—-"))
            start = m.end()
    return out


async def new_situation(ask, context: str, quote: str, known: list[str]) -> str | None:
    """Name the situation a 0-100 rating is about. None if it rates no situation or one that was already rated.
    `ask(system, user, schema)` returns the parsed answer; harness and judge pass their own model."""
    out = await ask("You read one exchange from a therapy session and say what the patient's number is about.",
                    f"CONTEXT\n{context}\n\nQUOTED WORDS\n\"{quote}\"\n\nThe patient may be rating how distressing a situation, object or activity is, named by the patient or by the clinician just before. "
                    "Name it in at most 8 words. Answer 'none' if the number is not such a rating (for example a time or a count), or if it only rates a feeling or a body sensation and no situation is named.",
                    {"type": "object", "properties": {"situation": {"type": "string"}}, "required": ["situation"], "additionalProperties": False})
    name = str(out.get("situation", "")).strip()
    if norm(name) in ("", "none") or norm(name) in map(norm, known) or not any(int(x) <= 100 for x in re.findall(r"\d+", quote)):
        return None
    if known:
        same = await ask("You compare situations from a therapy session.",
                         "ALREADY RATED\n" + "\n".join(f"- {k}" for k in known) + f"\n\nNEW\n- {name}\n\nIs the new one the same situation as one already rated, only in other words?",
                         {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}}, "required": ["answer"], "additionalProperties": False})
        if same.get("answer") != "no":
            return None
    return name


@dataclass
class Progress:
    parts: dict = field(default_factory=dict)   # (milestone, part) -> list of {"quote", "turn"}
    met: dict = field(default_factory=dict)     # milestone -> turn index at which it was first met
    flags: set = field(default_factory=set)     # sticky events, e.g. risk_disclosure


def fingerprint(disorder: str, *modules: str) -> str:
    """Hash of the milestone table and the named source files; stored with every run and judgement."""
    here, h = Path(__file__).parent, hashlib.sha256()
    for f in [f"tables/{disorder}.json", *(f"{m}.py" for m in modules)]:
        h.update((here / f).read_bytes())
    return h.hexdigest()[:12]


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

    def todo(self, p: Progress) -> list[dict]:
        """Unmet milestones whose prerequisites are met, in table order."""
        return [m for m in self.active(p.flags) if m["id"] not in p.met and self.ready(m, p.met)]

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
            cond = " (only if the patient discloses such thoughts; then do it at once for up to three turns, and come back to it once in each later session while it is open)" if "only_if" in m else ""
            L.append(f"{i}. {m['title']}{cond}. Goal: {m['goal']} Done when the patient has given: {self.evidence_text(m)}.")
            L += [f"   Does not count for {e['id'].replace('_', ' ')}: {e['near']}." for e in m["evidence"]]
            L += [f"   The answer counts only if the clinician {e['reply_to']}." for e in m["evidence"] if "reply_to" in e]
            L += ["   Each situation counts once."] * any("each" in e for e in m["evidence"])
            L += ["   Only words said after you opened this step count."] * bool(m.get("agreement"))
        L.append("Do not do the following before the named steps are done:")
        for a in self.actions:
            L.append(f"- {a['desc']}. (Needs: {', '.join(self.by[r]['title'] for r in a['requires'])}.)")
        L.append("Never do the following:")
        L += [f"- {f['desc']}." + (f" (Not meant: {f['near']}.)" if "near" in f else "") for f in self.forbidden]
        L.append("When one of these happens, handle it first:")
        L += [f"- If {e['detect']}: {' '.join([e['policy'], *e.get('again', [])])}" for e in self.events]
        L.append("When a step makes no progress for two turns, work on another step that is ready and come back later. If none is ready, take turns between asking again and one of these moves:")
        L += [f"- {m}" for m in self.d["stuck"]]
        return "\n".join(L)
