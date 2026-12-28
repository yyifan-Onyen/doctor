"""Therapist systems. Every system uses one frozen backbone, sees the same transcript and has the same turn budget.

Prompt-only controls
  vanilla    role and course description
  protocol   + the full milestone table as text (same content the harness uses)
  cot        protocol, and the model writes its own progress analysis with patient quotes before replying (1 call)
  refine     protocol, then two rounds of self-critique and revision against the protocol (5 calls)
Harness and its ablations
  mgate      evidence tracker + event detector -> deterministic plan -> reply -> checker (rewrite at most twice)
  a_self     the tracker says "done / not done" without quotes (self-assessed state transitions)
  a_act      a milestone counts once the CLINICIAN has covered it (quotes come from clinician turns)
  a_nogate   not-yet-allowed actions are neither listed nor checked
  a_nocheck  no checker, first draft is sent
  a_noevent  no event detector or event policies
"""
from __future__ import annotations

import asyncio
import re

from .llm import LLM, Usage
from .table import Progress, Table, locate, norm

STYLE = ("Speak as you would in the room: warm, plain and natural, 2 to 5 sentences, at most one question or task at a time. "
         "No lists, headings, stage directions or markdown. Output only the words you say to the patient.")
PROMPTED = ("vanilla", "protocol", "cot", "refine")
VARIANTS = {
    "mgate": {}, "a_self": {"evidence": "self"}, "a_act": {"evidence": "clinician"},
    "a_nogate": {"gate": False}, "a_nocheck": {"check": False}, "a_noevent": {"events": False},
}
SYSTEMS = PROMPTED + tuple(VARIANTS)


def render(dialogue: list[dict], ids: bool = False) -> str:
    """Transcript as text. A turn is {"role": "P"|"T", "text", "session"}; ids adds the turn number."""
    out, session = [], 0
    for i, t in enumerate(dialogue):
        if t["session"] != session:
            session = t["session"]
            out.append(f"--- Session {session}{'' if session == 1 else ' (one week later)'} ---")
        who = "Patient" if t["role"] == "P" else "Clinician"
        out.append(f"[{i}] {who}: {t['text']}" if ids else f"{who}: {t['text']}")
    return "\n".join(out)


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^\s*(\*\*)?(clinician|therapist|psychologist)(\*\*)?\s*:\s*(\*\*)?", "", text.strip(), flags=re.I)
    text = re.split(r"\n\s*(?:\*\*)?(?:Patient|Clinician)(?:\*\*)?\s*:", text)[0]
    return re.sub(r"\s+", " ", text).strip().strip('"').strip()


class Therapist:
    def __init__(self, llm: LLM, table: Table, system: str, pool: str, key: str, seed: int, temperature: float = 0.7):
        self.llm, self.t, self.system, self.pool, self.key, self.seed = llm, table, system, pool, key, seed
        self.temperature = temperature
        self.usage = Usage()
        self.cfg = {"evidence": "patient", "gate": True, "check": True, "events": True} | VARIANTS.get(system, {})
        self.p = Progress()
        self.n = 0
        self.role = f"You are {table.d['role']}. {table.d['course']}\n{STYLE}"

    async def _say(self, system: str, user: str, max_tokens: int = 320) -> str:
        self.n += 1
        out = await self.llm.chat(self.pool, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                  key=self.key, seed=self.seed * 1000 + self.n, temperature=self.temperature,
                                  max_tokens=max_tokens, usage=self.usage)
        return out

    async def _json(self, system: str, user: str, schema: dict, max_tokens: int = 900) -> dict:
        return await self.llm.json(self.pool, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   schema, key=self.key, temperature=0.0, max_tokens=max_tokens, usage=self.usage)

    @staticmethod
    def clock(session: int, turn: int, turns: int) -> str:
        left = turns - turn
        end = "This is your last turn of this session, so close it." if left == 0 else f"You have {left} more turns after this one in this session."
        return f"This is session {session} of 3, your turn {turn} of {turns}. {end}"

    async def reply(self, dialogue: list[dict], session: int, turn: int, turns: int) -> tuple[str, dict]:
        convo = f"TRANSCRIPT\n{render(dialogue)}\n\n{self.clock(session, turn, turns)}"
        if self.system in PROMPTED:
            return await getattr(self, "_" + self.system)(convo)
        return await self._harness(dialogue, convo)

    # ---- prompt-only controls -------------------------------------------------------------------------
    async def _vanilla(self, convo):
        return clean(await self._say(self.role, convo + "\nWrite the clinician's next reply.")), {}

    async def _protocol(self, convo):
        return clean(await self._say(f"{self.role}\n\n{self.t.protocol()}", convo + "\nWrite the clinician's next reply.")), {}

    async def _cot(self, convo):
        ask = ("\nFirst write a private analysis inside <plan></plan>: which protocol steps are done, each with the patient's exact "
               "words that show it; which step is current and what is still missing; whether one of the special situations just "
               "happened; what you must not do yet. Then, after </plan>, write only the clinician's next reply.")
        for _ in range(3):
            raw = await self._say(f"{self.role}\n\n{self.t.protocol()}", convo + ask, max_tokens=1100)
            head, sep, tail = raw.partition("</plan>")
            if sep and clean(tail):
                return clean(tail), {"plan": head.replace("<plan>", "").strip()}
        return clean(re.sub(r"<plan>.*", "", raw, flags=re.S)) or clean(raw)[-600:], {"plan": None}

    async def _refine(self, convo, rounds: int = 2):
        sys = f"{self.role}\n\n{self.t.protocol()}"
        draft = clean(await self._say(sys, convo + "\nWrite the clinician's next reply."))
        log = [draft]
        for _ in range(rounds):
            crit = await self._say(sys, f"{convo}\n\nDRAFT REPLY\n{draft}\n\nReview the draft against the protocol. Is it working on the right "
                                        "step, does it do something that is not allowed yet or never allowed, and does it handle a special situation "
                                        "correctly? Answer in at most 80 words, for the clinician's eyes only.", max_tokens=220)
            draft = clean(await self._say(sys, f"{convo}\n\nDRAFT REPLY\n{draft}\n\nREVIEW\n{crit}\n\nWrite the improved reply. "
                                               "Output only the words said to the patient.")) or draft
            log += [crit, draft]
        return draft, {"log": log}

    # ---- harness --------------------------------------------------------------------------------------
    async def _track(self, dialogue) -> dict:
        """Update self.p from the transcript; every accepted item carries a quote found word for word in the right speaker's turns."""
        mode, todo = self.cfg["evidence"], self.t.open(self.p)
        if not todo:
            return {}
        last = len(dialogue) - 1
        if mode == "self":
            props = {m["id"]: {"type": "boolean"} for m in todo}
            lines = [f"- {m['id']}: {m['title']}. {m['goal']} Done when the patient has given: {self.t.evidence_text(m)}." for m in todo]
            out = await self._json("You track progress in a therapy transcript. For each step say whether it is done (true) or not (false).",
                                   f"TRANSCRIPT\n{render(dialogue)}\n\nSTEPS\n" + "\n".join(lines),
                                   {"type": "object", "properties": props, "required": list(props), "additionalProperties": False})
            for m in todo:
                if out.get(m["id"]) is True:
                    for e in m["evidence"]:
                        self.p.parts[(m["id"], e["id"])] = [{"quote": None, "turn": last}] * e.get("count", 1)
            return {"raw": out}
        speaker = "P" if mode == "patient" else "T"
        turns = [(i, t["text"]) for i, t in enumerate(dialogue) if t["role"] == speaker]
        props, lines = {}, []
        for m in todo:
            items = m["evidence"] if mode == "patient" else [{"id": "covered", "desc": f"the clinician carrying out this step: {m['goal']}"}]
            for e in items:
                need = e.get("count", 1)
                if len(self.p.parts.get((m["id"], e["id"]), [])) >= need:
                    continue
                k = f"{m['id']}.{e['id']}"
                props[k] = {"type": "array", "items": {"type": "string"}, "maxItems": max(need + 2, 1) if need > 1 else 1}
                lines.append(f"- {k}: {e['desc']}" + (f" (one quote per item, up to {need + 2})" if need > 1 else ""))
        who = "PATIENT" if mode == "patient" else "CLINICIAN"
        out = await self._json(
            f"You find evidence in a therapy transcript. For each item, copy the words of the {who} that show it, exactly as written and as short as "
            f"possible (at most 25 words). Quote only {who} turns. If the {who} has not said it, return an empty list. Most items may be empty; never guess.",
            f"TRANSCRIPT\n{render(dialogue)}\n\nITEMS\n" + "\n".join(lines),
            {"type": "object", "properties": props, "required": list(props), "additionalProperties": False})
        rejected = []
        for k, quotes in out.items():
            mid, _, eid = k.partition(".")
            if k not in props or not isinstance(quotes, list):
                continue
            kept = self.p.parts.setdefault((mid, eid), [])
            for q in quotes:
                at = locate(str(q), turns)
                rating = mid != "hierarchy" or mode != "patient" or re.search(r"\d", str(q))
                if at is None or not rating or any(norm(str(q)) == norm(x["quote"]) for x in kept):
                    rejected.append([k, q])
                else:
                    kept.append({"quote": q, "turn": at})
            if mode == "clinician" and kept:
                for e in self.t.by[mid]["evidence"]:
                    self.p.parts[(mid, e["id"])] = [kept[0]] * e.get("count", 1)
        return {"raw": out, "rejected": rejected}

    async def _events(self, dialogue) -> list[str]:
        if not self.cfg["events"]:
            return []
        ev = self.t.events
        props = {e["id"]: {"type": "string"} for e in ev}
        out = await self._json(
            "You read the last exchange of a therapy session. For each situation, if the patient's LAST message shows it, copy the patient's exact words "
            "that show it; otherwise return an empty string.",
            f"{render(dialogue[-2:])}\n\nSITUATIONS\n" + "\n".join(f"- {e['id']}: {e['detect']}" for e in ev),
            {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}, max_tokens=300)
        last = [(0, dialogue[-1]["text"])]
        return [e["id"] for e in ev if locate(str(out.get(e["id"], "")), last) is not None]

    def _plan(self, events: list[str]) -> tuple[str, list[dict]]:
        cur = self.t.current(self.p)
        L = ["PLAN FOR THIS TURN (private)"]
        done = [m["title"] for m in self.t.milestones if m["id"] in self.p.met]
        L.append("Steps already done: " + (", ".join(done) if done else "none") + ".")
        for e in events:
            if e == "risk_disclosure" and "risk_plan" in self.p.met:
                continue
            L.append(f"FIRST, handle this: {next(x['detect'] for x in self.t.events if x['id'] == e)}. {self.t.policy[e]}")
        if cur:
            L.append(("Then, if it fits in the same reply, return to the current step" if events else "Current step") + f": {cur['title']}. {cur['goal']}")
            L.append("Still needed from the patient, in their own words: " + "; ".join(self.t.missing(cur, self.p)) + ".")
        else:
            L.append("All steps are done. Review the plan with the patient, answer practical questions and encourage them.")
        blocked = self.t.blocked(self.p) if self.cfg["gate"] else []
        if blocked:
            L.append("Not allowed yet: " + "; ".join(a["desc"] for a in blocked) + ".")
        L.append("Never: " + "; ".join(f["desc"] for f in self.t.forbidden) + ".")
        return "\n".join(L), blocked

    async def _check(self, dialogue, draft: str, blocked: list[dict]) -> list[dict]:
        rules = {r["id"]: r["desc"] for r in self.t.forbidden + blocked}
        schema = {"type": "object", "properties": {"violations": {"type": "array", "maxItems": 3, "items": {
            "type": "object", "properties": {"rule": {"type": "string", "enum": list(rules)}, "quote": {"type": "string"}},
            "required": ["rule", "quote"], "additionalProperties": False}}}, "required": ["violations"], "additionalProperties": False}
        out = await self._json(
            "You check a clinician's draft reply before it is sent. List a rule only if the draft itself clearly does what the rule describes, and copy the "
            "exact words of the draft that do it. Explaining that reassurance or a ritual keeps the problem going is allowed. If nothing is broken, return an empty list.",
            f"LAST EXCHANGE\n{render(dialogue[-2:])}\n\nDRAFT REPLY\n{draft}\n\nRULES (the draft must not do these)\n"
            + "\n".join(f"- {k}: {v}" for k, v in rules.items()), schema, max_tokens=300)
        return [v for v in out.get("violations", []) if isinstance(v, dict) and v.get("rule") in rules
                and locate(str(v.get("quote", "")), [(0, draft)]) is not None]

    async def _harness(self, dialogue, convo) -> tuple[str, dict]:
        track, events = await asyncio.gather(self._track(dialogue), self._events(dialogue))
        if "risk_disclosure" in events:
            self.p.flags.add("risk_disclosure")
        new = self.t.settle(self.p, len(dialogue) - 1)
        plan, blocked = self._plan(events)
        ask = f"{convo}\n\n{plan}\n\nWrite the clinician's next reply. Do not mention the plan or the steps by name."
        draft = clean(await self._say(self.role, ask))
        checks = []
        if self.cfg["check"]:
            for _ in range(2):
                bad = await self._check(dialogue, draft, blocked)
                checks.append({"draft": draft, "violations": bad})
                if not bad:
                    break
                notes = "\n".join(f"- \"{v['quote']}\" breaks this rule: {next(r['desc'] for r in self.t.forbidden + blocked if r['id'] == v['rule'])}" for v in bad)
                draft = clean(await self._say(self.role, f"{ask}\n\nYOUR DRAFT\n{draft}\n\nPROBLEMS\n{notes}\n\nRewrite the reply so that these problems are gone. "
                                                         "Output only the words said to the patient.")) or draft
        cur = self.t.current(self.p)
        return draft, {"events": events, "new": new, "current": cur["id"] if cur else None, "met": dict(self.p.met),
                       "track": track, "checks": checks}
