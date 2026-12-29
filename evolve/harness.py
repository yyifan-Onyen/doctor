"""The part of the therapist that may be edited: small rules `visible state -> next step`, additions to the protocol text, and how much of the
transcript is read. A rule is data and never code: its condition is parsed and only the names below are allowed. Nothing here sees the simulator.

  session, turn, left   number of the session, of the clinician's turn in it, and of the turns left, this one included
  planned               an exposure is planned for this session
  last, fall, peak      newest rating of the patient in this session, how far it fell from the one before, and the highest; -1, 0, -1 without one
  n(), n("r")           ratings in this session; ratings since rule r was first used in it (0 if never used)
  since("r")            clinician turns since rule r was last used in this session, 99 if never
  used("r")             how often rule r was used in this session
  says("...")           the model's yes or no to: does the patient's last message show that ...
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass, field

from course.measure import numbers
from course.table import EXPOSURE_SESSIONS, TURNS
from course.therapist import Clinician
from mgate.therapist import WRITE, render

NAMES = ("session", "turn", "left", "planned", "last", "fall", "peak")
CALLS = ("n", "since", "used", "says")
NODES = (
    ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq,
    ast.NotEq, ast.BinOp, ast.Add, ast.Sub, ast.Name, ast.Load, ast.Constant, ast.Call,
)  # fmt: skip
WINDOWS = ("all", "session")
NOT_SAID = "the patient says something else, for example only a number, a feeling, a worry or a question"


def parse(when: str) -> ast.Expression:
    tree = ast.parse(when.strip(), mode="eval")
    for x in ast.walk(tree):
        if not isinstance(x, NODES):
            raise ValueError(f"not allowed in a condition: {type(x).__name__}")
        if isinstance(x, ast.Call) and not (
            isinstance(x.func, ast.Name)
            and x.func.id in CALLS
            and not x.keywords
            and len(x.args) <= 1
            and all(isinstance(a, ast.Constant) and isinstance(a.value, str) for a in x.args)
            and (x.args or x.func.id == "n")
        ):
            raise ValueError("not allowed in a condition: this call")
        if isinstance(x, ast.Name) and x.id not in NAMES + CALLS:
            raise ValueError(f"unknown name: {x.id}")
        if isinstance(x, ast.Constant) and not isinstance(x.value, (int, float, str, bool)):
            raise ValueError("unknown constant")
    return tree


def questions(tree: ast.AST) -> list[str]:
    return [x.args[0].value for x in ast.walk(tree) if isinstance(x, ast.Call) and x.func.id == "says"]


@dataclass
class Harness:
    rules: list[dict] = field(default_factory=list)  # {"id", "when", "do"}, the first one that holds is used
    notes: list[str] = field(default_factory=list)  # added to the protocol
    window: str = "all"

    def __post_init__(self):
        ids = [r["id"] for r in self.rules]
        if len(ids) != len(set(ids)) or self.window not in WINDOWS:
            raise ValueError("two rules with one id, or an unknown window")
        self.trees = {r["id"]: parse(r["when"]) for r in self.rules}
        for t in self.trees.values():
            for x in ast.walk(t):
                if isinstance(x, ast.Call) and x.func.id != "says" and x.args and x.args[0].value not in ids:
                    raise ValueError(f"unknown rule: {x.args[0].value}")

    def as_dict(self) -> dict:
        return {"rules": self.rules, "notes": self.notes, "window": self.window}


class Evolved(Clinician):
    """The `protocol` system with a harness on top. An empty harness is `protocol` itself."""

    def __init__(self, llm, harness: Harness, pool: str, key: str, seed: int):
        super().__init__(llm, "protocol", pool, key, seed)
        self.h, self.at = harness, 0
        if harness.notes:
            self.text += "\n\nADDITIONS TO THE PROTOCOL\n" + "\n".join(f"- {x}" for x in harness.notes)

    async def _says(self, dialogue, claims: list[str]) -> dict[str, bool]:
        """One call for all questions of this turn; every yes gets a second look, a forced choice in both orders. A 4B model says yes far too often:
        it took `Distress: 5.` for a ritual."""
        if not claims:
            return {}
        props = {f"q{i}": {"type": "string", "enum": ["yes", "no"]} for i in range(len(claims))}
        out = await self._json(
            "You read the last exchange of a therapy session. For each statement, say yes if the patient's LAST message shows it and no if it does not.",
            f"{render(dialogue[-2:])}\n\nSTATEMENTS\n" + "\n".join(f"- q{i}: {c}" for i, c in enumerate(claims)),
            {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
            max_tokens=20 + 12 * len(claims),
        )
        yes = [c for i, c in enumerate(claims) if out.get(f"q{i}") == "yes"]
        sure = await asyncio.gather(*(self._chosen(render(dialogue[-2:]), dialogue[-1]["text"], c, NOT_SAID) for c in yes))
        return dict.fromkeys(claims, False) | dict(zip(yes, sure))

    def _state(self, dialogue, session: int, turn: int, turns: int) -> dict:
        now = [t for t in dialogue if t["session"] == session]
        if session != self.at:
            self.at, self.log = session, []  # (turn, rule) used in this session
        given = [(t["turn"], v[-1]) for t in now if t["role"] == "P" for v in [numbers(t["text"])] if v]
        r = [v for _, v in given]
        first = lambda k: next((a for a, b in self.log if b == k), None)
        last = lambda k: next((a for a, b in reversed(self.log) if b == k), None)
        return {
            "session": session, "turn": turn, "left": turns - turn + 1, "planned": session in EXPOSURE_SESSIONS,
            "last": r[-1] if r else -1, "fall": r[-2] - r[-1] if len(r) > 1 else 0, "peak": max(r, default=-1),
            "n": lambda k=None: len(r) if k is None else 0 if first(k) is None else sum(a >= first(k) for a, _ in given),
            "since": lambda k: 99 if last(k) is None else turn - last(k),
            "used": lambda k: sum(b == k for _, b in self.log),
        }  # fmt: skip

    def _pick(self, state: dict, turn: int) -> dict | None:
        """The first rule that holds; its use is remembered."""
        for r in self.h.rules:
            if eval(compile(self.h.trees[r["id"]], r["id"], "eval"), {"__builtins__": {}}, state):
                self.log.append((turn, r["id"]))
                return r
        return None

    async def reply(self, dialogue: list[dict], session: int, turn: int, turns: int) -> tuple[str, dict]:
        clock, state = self.clock(session, turn, turns), self._state(dialogue, session, turn, turns)
        asked = list(dict.fromkeys(q for t in self.h.trees.values() for q in questions(t)))
        answers = await self._says(dialogue, asked)
        state["says"] = lambda c: answers[c]
        rule = self._pick(state, turn)
        note = f"{clock}\n{WRITE}"
        if rule:
            note = f"{clock}\nPLAN FOR THIS TURN (private)\n{rule['do']}\n{WRITE} Do not mention the plan or name the steps."
        seen = dialogue if self.h.window == "all" else [t for t in dialogue if t["session"] == session]
        return (await self._fresh(seen, self.text, note))[0], {"rule": rule["id"] if rule else None}


def used_in(harness: Harness, sessions: list[dict]) -> set[str]:
    """The rules that would be used at least once in sessions that have taken place, once with every says() true and once with every says() false."""
    out = set()
    for answer in (True, False):
        for d in sessions:
            doc = Evolved(None, harness, "", "", 0)
            for i, t in enumerate(d["turns"]):
                if t["role"] == "T":
                    state = doc._state(d["turns"][:i], t["session"], t["turn"], TURNS[t["session"] - 1])
                    rule = doc._pick(state | {"says": lambda c, answer=answer: answer}, t["turn"])
                    out |= {rule["id"]} if rule else set()
    return out
