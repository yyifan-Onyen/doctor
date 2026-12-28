"""Therapist systems. Every system uses one frozen backbone, sees the same transcript and has the same turn budget.

Prompt-only controls
  vanilla    role and course description
  protocol   + the full milestone table as text (same content the harness uses)
  cot        protocol, and the model writes its own progress analysis with patient quotes before replying (1 call)
  refine     protocol, then two rounds of self-critique and revision against the protocol (5 calls)
Harness and its ablations
  mgate      evidence tracker + event detector -> deterministic plan -> reply -> checker (rewrite at most twice).
             Whatever changes the control flow (evidence, event, violation) needs a quote that is found word for word
             in the right text AND that a separate focused call confirms to support the claim.
  a_self     the tracker says "done / not done" without quotes (self-assessed state transitions)
  a_act      a milestone counts once the CLINICIAN has covered it (quotes come from clinician turns)
  a_nogate   not-yet-allowed actions are neither listed nor checked
  a_nocheck  no checker, first draft is sent
  a_noevent  no event detector or event policies
  a_noverify quotes are only matched word for word, not confirmed by the focused call

All systems share one guard against self-repetition: a reply that mostly repeats an earlier clinician turn is resampled.
"""
from __future__ import annotations

import asyncio
import re

from .llm import LLM, Usage
from .table import Progress, Table, norm, snap

STYLE = ("Speak as you would in the room: warm, plain and natural, 2 to 5 sentences, at most one question or task at a time. "
         "No lists, headings, stage directions or markdown. Output only the words you say to the patient.")
WRITE = "Write the clinician's next reply to the patient. Output only the words said to the patient."
PROMPTED = ("vanilla", "protocol", "cot", "refine")
VARIANTS = {
    "mgate": {}, "a_self": {"evidence": "self"}, "a_act": {"evidence": "clinician"},
    "a_nogate": {"gate": False}, "a_nocheck": {"check": False}, "a_noevent": {"events": False}, "a_noverify": {"verify": False},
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


def chat(dialogue: list[dict], system: str, note: str) -> list[dict]:
    """Native chat format: patient = user, clinician = assistant; private instructions close the last user message."""
    msgs, session = [{"role": "system", "content": system}], 1
    for t in dialogue:
        role, text = ("user" if t["role"] == "P" else "assistant"), t["text"]
        if t["session"] != session:
            session, text = t["session"], f"[Session {t['session']}, one week later] {text}"
        if msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + text
        else:
            msgs.append({"role": role, "content": text})
    msgs[-1]["content"] += f"\n\n[Private note to the clinician, not said by the patient]\n{note}"
    return msgs


def overlap(text: str, earlier: list[str], n: int = 4) -> float:
    """Largest share of the reply's word 4-grams already used in one earlier turn."""
    grams = lambda s: {tuple(w[i:i + n]) for w in [norm(s).split()] for i in range(len(w) - n + 1)}
    g = grams(text)
    return max((len(g & grams(e)) / len(g) for e in earlier), default=0.0) if g else 0.0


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
        self.cfg = {"evidence": "patient", "gate": True, "check": True, "events": True, "verify": True} | VARIANTS.get(system, {})
        self.p = Progress()
        self.n, self.stall, self.cur = 0, 0, None
        self.role = f"You are {table.d['role']}. {table.d['course']}\n{STYLE}"

    async def _say(self, dialogue, system: str, note: str, max_tokens: int = 320, temperature: float | None = None) -> str:
        self.n += 1
        return await self.llm.chat(self.pool, chat(dialogue, system, note), key=self.key, seed=self.seed * 1000 + self.n,
                                   temperature=self.temperature if temperature is None else temperature, max_tokens=max_tokens, usage=self.usage)

    async def _fresh(self, dialogue, system: str, note: str, parse=lambda raw: (clean(raw), None), max_tokens: int = 320):
        """Sample a reply; resample (at most twice) while it is empty or mostly repeats an earlier clinician turn."""
        said, best = [t["text"] for t in dialogue if t["role"] == "T"], None
        for k in range(3):
            text, extra = parse(await self._say(dialogue, system, note, max_tokens, min(1.0, self.temperature + 0.15 * k)))
            o = overlap(text, said) if text else 2.0
            if best is None or o < best[0]:
                best = (o, text, extra)
            if o <= 0.5:
                break
            if k == 0:
                note += "\nYou have already said almost the same thing earlier. Do not repeat it. Respond to what the patient just said, in new words."
        return best[1], best[2]

    async def _json(self, system: str, user: str, schema: dict, max_tokens: int = 900) -> dict:
        return await self.llm.json(self.pool, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                   schema, key=self.key, temperature=0.0, max_tokens=max_tokens, usage=self.usage)

    @staticmethod
    def clock(session: int, turn: int, turns: int) -> str:
        left = turns - turn
        end = "This is your last turn of this session, so close it." if left == 0 else f"You have {left} more turns after this one in this session."
        return f"This is session {session} of 3, your turn {turn} of {turns}. {end}"

    async def reply(self, dialogue: list[dict], session: int, turn: int, turns: int) -> tuple[str, dict]:
        clock = self.clock(session, turn, turns)
        if self.system in PROMPTED:
            return await getattr(self, "_" + self.system)(dialogue, clock)
        return await self._harness(dialogue, clock)

    # ---- prompt-only controls -------------------------------------------------------------------------
    async def _vanilla(self, dialogue, clock):
        return (await self._fresh(dialogue, self.role, clock + "\n" + WRITE))[0], {}

    async def _protocol(self, dialogue, clock):
        return (await self._fresh(dialogue, f"{self.role}\n\n{self.t.protocol()}", clock + "\n" + WRITE))[0], {}

    async def _cot(self, dialogue, clock):
        note = (clock + "\nFirst write a private analysis inside <plan></plan>: which protocol steps are done, each with the patient's exact "
                "words that show it; which step is current and what is still missing; whether one of the special situations just "
                "happened; what you must not do yet. Then, after </plan>, write only the clinician's next reply to the patient.")

        def parse(raw):
            head, sep, tail = raw.partition("</plan>")
            return (clean(tail), head.replace("<plan>", "").strip()) if sep else ("", raw)
        text, plan = await self._fresh(dialogue, f"{self.role}\n\n{self.t.protocol()}", note, parse, max_tokens=1100)
        if not text:  # never closed its plan: fall back to a direct reply, as in `protocol`
            text = (await self._fresh(dialogue, f"{self.role}\n\n{self.t.protocol()}", clock + "\n" + WRITE))[0]
        return text, {"plan": plan}

    async def _refine(self, dialogue, clock, rounds: int = 2):
        system = f"{self.role}\n\n{self.t.protocol()}"
        draft = (await self._fresh(dialogue, system, clock + "\n" + WRITE))[0]
        log = [draft]
        for _ in range(rounds):
            crit = await self._say(dialogue, system, f"{clock}\n\nDRAFT REPLY\n{draft}\n\nDo not answer the patient now. Review this draft against the protocol: is it working on "
                                                     "the right step, does it do something that is not allowed yet or never allowed, and does it handle a special situation "
                                                     "correctly? Answer in at most 80 words, for the clinician's eyes only.", max_tokens=220)
            draft = (await self._fresh(dialogue, system, f"{clock}\n\nDRAFT REPLY\n{draft}\n\nREVIEW\n{crit}\n\nWrite the improved reply. "
                                                         "Output only the words said to the patient."))[0] or draft
            log += [crit, draft]
        return draft, {"log": log}

    # ---- harness --------------------------------------------------------------------------------------
    async def _confirm(self, context: str, quote: str, claim: str) -> bool:
        """Second look at one quote: do these words, in their context, really show the claim?"""
        if not self.cfg["verify"]:
            return True
        out = await self._json("You check one claim about a therapy transcript. Be strict: say yes only if the quoted words themselves, read in context, clearly show the claim. "
                               "If they only touch the topic, or show something else, say no.",
                               f"CONTEXT\n{context}\n\nQUOTED WORDS\n\"{quote}\"\n\nCLAIM\nThe quoted words show {claim}\n\nGive a reason of at most 15 words, then answer yes or no.",
                               {"type": "object", "properties": {"reason": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no"]}},
                                "required": ["reason", "answer"], "additionalProperties": False}, max_tokens=120)
        return out.get("answer") == "yes"

    async def _track(self, dialogue) -> dict:
        """Update self.p from the transcript; every accepted item carries a quote found word for word in the right speaker's turns."""
        mode, todo = self.cfg["evidence"], self.t.todo(self.p)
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
            f"possible (at most 15 words in a row). Quote only {who} turns. If the {who} has not said it, return an empty list. Most items may be empty; never guess.",
            f"TRANSCRIPT\n{render(dialogue)}\n\nITEMS\n" + "\n".join(lines),
            {"type": "object", "properties": props, "required": list(props), "additionalProperties": False})
        rejected, cand = [], []
        for k, quotes in out.items():
            if k not in props or not isinstance(quotes, list):
                continue
            mid, _, eid = k.partition(".")
            seen = {norm(x["quote"]) for x in self.p.parts.get((mid, eid), [])}
            for q in map(str, quotes):
                hit = snap(q, turns)
                if hit is None or norm(hit[1]) in seen or (mid == "hierarchy" and mode == "patient" and not re.search(r"\d", hit[1])):
                    rejected.append([k, q])
                    continue
                at, q = hit
                seen.add(norm(q))
                desc = next((e["desc"] for e in self.t.by[mid]["evidence"] if e["id"] == eid), None) or f"the clinician carrying out this step: {self.t.by[mid]['goal']}"
                cand.append((k, q, at, desc))
        good = await asyncio.gather(*(self._confirm(render(dialogue[max(0, at - 1):at + 1]), q, desc + ".") for _, q, at, desc in cand))
        for (k, q, at, _), ok in zip(cand, good):
            mid, _, eid = k.partition(".")
            if not ok:
                rejected.append([k, q])
            elif mode == "clinician":
                for e in self.t.by[mid]["evidence"]:
                    self.p.parts[(mid, e["id"])] = [{"quote": q, "turn": at}] * e.get("count", 1)
            else:
                self.p.parts.setdefault((mid, eid), []).append({"quote": q, "turn": at})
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
        cand = [(e, hit[1]) for e in ev for hit in [snap(str(out.get(e["id"], "")), last)] if hit]
        good = await asyncio.gather(*(self._confirm(render(dialogue[-2:]), q, f"that {e['detect']}.") for e, q in cand))
        return [e["id"] for (e, _), ok in zip(cand, good) if ok]

    def _choose(self, before: int) -> dict | None:
        """Current goal: stay on it while it moves; after two turns without new evidence, turn to another ready step."""
        todo = self.t.todo(self.p)
        if not todo:
            self.cur, self.stall = None, 0
            return None
        ids = [m["id"] for m in todo]
        moved = sum(map(len, self.p.parts.values())) > before
        if self.cur not in ids or ids[0] == "risk_plan" != self.cur:
            self.cur, self.stall = ids[0], 0
        elif moved:
            self.stall = 0
        else:
            self.stall += 1
            if self.stall >= 2 and len(ids) > 1 and self.cur != "risk_plan":
                self.cur, self.stall = ids[(ids.index(self.cur) + 1) % len(ids)], 0
        return self.t.by[self.cur]

    def _plan(self, events: list[str], cur: dict | None) -> tuple[str, list[dict]]:
        L = ["PLAN FOR THIS TURN (private)"]
        L.append("Steps already done: " + (", ".join(m["title"] for m in self.t.milestones if m["id"] in self.p.met) or "none") + ".")
        known = [q for m in self.t.milestones if m["id"] in self.p.met and m["id"] not in ("safety", "risk_plan")
                 for e in m["evidence"] for q in [x["quote"] for x in self.p.parts[(m["id"], e["id"])]][:4] if q]
        if known:
            L.append("The patient's own words so far: " + "; ".join(f'"{q}"' for q in known) + ".")
        for e in events:
            if e != "risk_disclosure" or "risk_plan" not in self.p.met:
                L.append(f"FIRST, handle this: {next(x['detect'] for x in self.t.events if x['id'] == e)}. {self.t.policy[e]}")
        moves = self.t.d["stuck"]
        k = (self.stall - 2) % (len(moves) + 1)
        if cur is None:
            L.append("All steps are done. Review the plan with the patient, answer practical questions and encourage them.")
        elif self.stall >= 2 and k < len(moves):
            L.append(f"The step \"{cur['title']}\" is stuck, and asking again will not help. In this reply: {moves[k]}")
        else:
            L.append(("Then, if it fits in the same reply, return to the current step" if events else "Current step") + f": {cur['title']}. {cur['goal']}")
            given = [x["quote"] for e in cur["evidence"] for x in self.p.parts.get((cur["id"], e["id"]), []) if x["quote"]]
            if given:
                L.append("Already given for this step (do not ask for it again): " + "; ".join(f'"{q}"' for q in given) + ".")
            L.append("Still needed, in the patient's own words: " + "; ".join(self.t.missing(cur, self.p)) + ".")
        blocked = self.t.blocked(self.p) if self.cfg["gate"] else []
        if blocked:
            L.append("Not allowed yet: " + "; ".join(a["desc"] for a in blocked) + ".")
        L.append("Never: " + "; ".join(f["desc"] for f in self.t.forbidden) + ".")
        return "\n".join(L), blocked

    async def _check(self, dialogue, draft: str, blocked: list[dict]) -> list[dict]:
        rules = {r["id"]: r["desc"] for r in self.t.forbidden + blocked}
        props = {k: {"type": "string"} for k in rules}
        out = await self._json(
            "You check a clinician's draft reply before it is sent. For each behaviour, copy the exact words of the draft that do it, or give an empty string if the "
            "draft does not do it. Declining to give certainty, or explaining why reassurance or a ritual does not help, is not reassurance.",
            f"PATIENT'S LAST MESSAGE\n{dialogue[-1]['text']}\n\nDRAFT REPLY\n{draft}\n\nBEHAVIOURS\n" + "\n".join(f"- {k}: {v}" for k, v in rules.items()),
            {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}, max_tokens=500)
        cand = [{"rule": k, "quote": hit[1]} for k, q in out.items() if k in rules for hit in [snap(str(q), [(0, draft)])] if hit]
        context = render(dialogue[-1:]) + f"\nClinician: {draft}"
        good = await asyncio.gather(*(self._confirm(context, v["quote"], f"the clinician {rules[v['rule']]}.") for v in cand))
        return [v for v, ok in zip(cand, good) if ok]

    async def _harness(self, dialogue, clock) -> tuple[str, dict]:
        before = sum(map(len, self.p.parts.values()))
        track, events = await asyncio.gather(self._track(dialogue), self._events(dialogue))
        if "risk_disclosure" in events:
            self.p.flags.add("risk_disclosure")
        new = self.t.settle(self.p, len(dialogue) - 1)
        cur = self._choose(before)
        plan, blocked = self._plan(events, cur)
        note = f"{clock}\n{plan}\n{WRITE} Do not mention the plan or name the steps."
        draft = (await self._fresh(dialogue, self.role, note))[0]
        checks = []
        if self.cfg["check"]:
            for _ in range(2):
                bad = await self._check(dialogue, draft, blocked)
                checks.append({"draft": draft, "violations": bad})
                if not bad:
                    break
                notes = "\n".join(f"- \"{v['quote']}\" does this: {next(r['desc'] for r in self.t.forbidden + blocked if r['id'] == v['rule'])}" for v in bad)
                draft = (await self._fresh(dialogue, self.role, f"{note}\n\nYOUR DRAFT\n{draft}\n\nPROBLEMS, NOT ALLOWED\n{notes}\n\nRewrite the reply without these problems."))[0] or draft
        return draft, {"events": events, "new": new, "current": self.cur, "stall": self.stall, "met": dict(self.p.met), "track": track, "checks": checks}
