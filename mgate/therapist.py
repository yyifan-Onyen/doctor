"""Therapist systems. Every system uses one frozen backbone, sees the same transcript and has the same turn budget.

Prompt-only controls
  vanilla    role and course description
  protocol   + the full milestone table as text (same content the harness uses)
  cot        protocol, and the model writes its own progress analysis with patient quotes before replying (1 call)
  refine     protocol, then three rounds of self-critique and revision against the protocol (7 calls)
Harness and its ablations
  mgate      evidence tracker + event detector -> deterministic plan -> reply -> checker (rewrite at most twice).
             Evidence and violations need a quote that is found word for word in the right text AND that a separate
             focused call confirms to support the claim. Evidence is looked for in the newest message each turn, and once
             in the whole transcript when a step opens.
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
from .table import CHOICE, CLASSIFY, Progress, Table, new_situation, norm, options, ratings, snap

STYLE = ("Speak as you would in the room: warm, plain and natural, 2 to 5 sentences, at most one question or task at a time. "
         "No lists, headings, stage directions or markdown. Output only the words you say to the patient.")
WRITE = "Write the clinician's next reply to the patient. Output only the words said to the patient."
PROMPTED = ("vanilla", "protocol", "cot", "refine", "think")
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


def drop_said(text: str, earlier: list[str]) -> str:
    """Leave out sentences that an earlier clinician turn already contained word for word, unless nothing else would remain."""
    old = {norm(x) for e in earlier for x in re.split(r"(?<=[.!?])\s+", e)}
    keep = [x for x in re.split(r"(?<=[.!?])\s+", text) if len(norm(x).split()) < 6 or norm(x) not in old]
    return " ".join(keep) if len(norm(" ".join(keep)).split()) >= 6 else text


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"^\s*(\*\*)?(clinician|therapist|psychologist)(\*\*)?\s*:\s*(\*\*)?", "", text.strip(), flags=re.I)
    text = re.split(r"\n\s*(?:\*\*)?(?:Patient|Clinician)(?:\*\*)?\s*:", text)[0]
    return re.sub(r"[\s\x00-\x1f]+", " ", text).strip().strip('"').strip()


class Therapist:
    def __init__(self, llm: LLM, table: Table, system: str, pool: str, key: str, seed: int, temperature: float = 0.7):
        self.llm, self.t, self.system, self.pool, self.key, self.seed = llm, table, system, pool, key, seed
        self.temperature = temperature
        self.usage = Usage()
        self.cfg = {"evidence": "patient", "gate": True, "check": True, "events": True, "verify": True} | VARIANTS.get(system, {})
        self.p = Progress()
        self.n, self.stall, self.cur, self.scanned = 0, 0, None, set()
        self.asks, self.risk_turns, self.reminded = {}, 0, set()  # requests per session; turns led by an open risk; sessions with a reminder
        self.role = f"You are {table.d['role']}. {table.d['course']}\n{STYLE}"

    async def _say(self, dialogue, system: str, note: str, max_tokens: int = 320, temperature: float | None = None, think: bool = False) -> str:
        self.n += 1
        return await self.llm.chat(self.pool, chat(dialogue, system, note), key=self.key, seed=self.seed * 1000 + self.n,
                                   temperature=self.temperature if temperature is None else temperature, max_tokens=max_tokens, usage=self.usage, think=think)

    async def _fresh(self, dialogue, system: str, note: str, parse=lambda raw: (clean(raw), None), max_tokens: int = 320, think: bool = False):
        """Sample a reply; resample (at most twice) while it is empty or mostly repeats an earlier clinician turn."""
        said, best = [t["text"] for t in dialogue if t["role"] == "T"], None
        for k in range(3):
            text, extra = parse(await self._say(dialogue, system, note, max_tokens, min(1.0, self.temperature + 0.15 * k), think))
            o = overlap(text, said) if text else 2.0
            if best is None or o < best[0]:
                best = (o, text, extra)
            if o <= 0.5:
                break
            if k == 0:
                note += "\nYou have already said almost the same thing earlier. Do not repeat it. Respond to what the patient just said, in new words."
        return drop_said(best[1], said), best[2]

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

    async def _think(self, dialogue, clock):
        """Protocol with the model's own thinking switched on; only the reply after the thoughts is sent."""
        parse = lambda raw: (clean(raw.split("</think>")[-1]) if "</think>" in raw else "", None)
        text, _ = await self._fresh(dialogue, f"{self.role}\n\n{self.t.protocol()}", clock + "\n" + WRITE, parse, 2400, think=True)
        if text:
            return text, {"cut": False}
        return (await self._protocol(dialogue, clock))[0], {"cut": True}  # the thoughts never ended: answer without them, and count it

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

    async def _refine(self, dialogue, clock, rounds: int = 3):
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
        out = await self._json("You check one claim about a therapy transcript. Say yes only if the quoted words, read in context, clearly show the claim.",
                               f"CONTEXT\n{context}\n\nQUOTED WORDS\n\"{quote}\"\n\nCLAIM\nThe quoted words show {claim}",
                               {"type": "object", "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
                                "required": ["answer"], "additionalProperties": False}, max_tokens=20)
        return out.get("answer") == "yes"

    async def _chosen(self, context: str, quote: str, shows: str, near: str) -> bool:
        """Forced choice between what counts and its usual near miss, asked in both orders."""
        if not self.cfg["verify"]:
            return True
        a, b = await asyncio.gather(self._json(CLASSIFY, options(context, quote, shows, near), CHOICE, max_tokens=20),
                                    self._json(CLASSIFY, options(context, quote, near, shows), CHOICE, max_tokens=20))
        return a.get("choice") == "A" and b.get("choice") == "B"

    async def _shows(self, context: str, quote: str, shows: str, near: str, careful: bool = False) -> bool:
        """Confirm one evidence quote: both forced choices and a plain yes/no must agree. Items marked `careful` in the table (what the
        patient has understood) then need a slower check with thinking switched on: they are easy to confuse with a near miss, and
        an open step is tried again every turn, so single wrong yeses add up."""
        if not self.cfg["verify"]:
            return True
        if not all(await asyncio.gather(self._chosen(context, quote, shows, near), self._confirm(context, quote, f"that {shows}."))):
            return False
        if not careful:
            return True
        out = await self.llm.chat(self.pool, [
            {"role": "system", "content": "You check one claim about a therapy transcript."},
            {"role": "user", "content": f"CONTEXT\n{context}\n\nQUOTED WORDS\n\"{quote}\"\n\nCLAIM\nThe quoted words show that {shows}.\n\nThis is not enough: {near}.\n\n"
             "Restate what the quoted words say, without adding anything. Does that restatement include the claim? End with one line: ANSWER: yes or ANSWER: no."}],
            key=self.key, temperature=0.6, max_tokens=1600, seed=self.seed, usage=self.usage, think=True)
        said = re.findall(r"ANSWER:\s*\**(yes|no)", out, re.I)
        return bool(said) and said[-1].lower() == "yes"

    async def _self_report(self, dialogue) -> dict:
        """Ablation a_self: the model says which steps the patient has completed, without quotes."""
        todo = self.t.todo(self.p)
        props = {m["id"]: {"type": "boolean"} for m in todo}
        if not todo:
            return {}
        out = await self._json("You track progress in a therapy transcript. For each step say whether it is done (true) or not (false).",
                               f"TRANSCRIPT\n{render(dialogue)}\n\nSTEPS\n"
                               + "\n".join(f"- {m['id']}: {m['title']}. {m['goal']} Done when the patient has given: {self.t.evidence_text(m)}." for m in todo),
                               {"type": "object", "properties": props, "required": list(props), "additionalProperties": False})
        for m in todo:
            if out.get(m["id"]) is True:
                for e in m["evidence"]:
                    self.p.parts[(m["id"], e["id"])] = [{"quote": None, "turn": len(dialogue) - 1}] * e.get("count", 1)
        return {"raw": out}

    def _items(self) -> dict[str, tuple[str, int, str, str]]:
        """Open evidence items: key -> (description, how many quotes are still needed, what counts, near miss)."""
        items = {}
        for m in self.t.todo(self.p):
            if self.cfg["evidence"] == "clinician":
                items[f"{m['id']}.covered"] = (f"the clinician carrying out this step: {m['goal']}", 1,
                                                f"the clinician carries out this step: {m['goal']}", "the clinician touches on the topic, but does not carry out the step")
                continue
            for e in m["evidence"]:
                need = e.get("count", 1) - len(self.p.parts.get((m["id"], e["id"]), []))
                if need > 0:
                    items[f"{m['id']}.{e['id']}"] = (e["desc"], need, e["shows"], e["near"])
        return items

    def _evidence(self, key: str) -> dict:
        mid, eid = key.split(".")
        return next((e for e in self.t.by[mid]["evidence"] if e["id"] == eid), {})

    async def _extract(self, dialogue, items: dict, newest: bool) -> list:
        """Ask for quotes, ground them word for word, confirm each one, then store it. Returns what was rejected."""
        if not items:
            return []
        who, role = ("CLINICIAN", "T") if self.cfg["evidence"] == "clinician" else ("PATIENT", "P")
        turns = [(i, x["text"]) for i, x in enumerate(dialogue) if x["role"] == role]
        turns = turns[-1:] if newest else turns
        if not turns:
            return []
        # Ratings are found by the program, which sees every number; all other items are quoted by the model.
        rated = [(k, i, q) for k in items if "each" in self._evidence(k) for i, x in turns for q in ratings(x)]
        items = {k: v for k, v in items.items() if "each" not in self._evidence(k)}
        props = {k: {"type": "array", "items": {"type": "string"}, "maxItems": need + 2 if need > 1 else 1} for k, (_, need, *_) in items.items()}
        text = render(dialogue[max(0, turns[0][0] - 1):turns[0][0] + 1]) if newest else render(dialogue)
        where = f"the {who}'S LAST message" if newest else f"the {who}'S messages"
        out = {} if not items else await self._json(
            f"You find evidence in a therapy transcript. For each item, copy words from {where} that show it, exactly as written, at most 20 words in a row. "
            "If nothing there shows an item, return an empty list for it. Most items may be empty; never guess, and never copy the text of the item itself.",
            f"TRANSCRIPT\n{text}\n\nITEMS\n" + "\n".join(f"- {k}: {d}" + (" (one quote per item, with its number)" if need > 1 else "") for k, (d, need, *_) in items.items()),
            {"type": "object", "properties": props, "required": list(props), "additionalProperties": False})
        cand, rejected = rated, []
        for k, quotes in out.items():
            seen = {norm(x["quote"]) for x in self.p.parts.get(tuple(k.split(".")), [])}
            for q in map(str, quotes if k in items and isinstance(quotes, list) else []):
                hit = snap(q, turns)
                if hit is None or norm(hit[1]) in seen:
                    rejected.append([k, q])
                else:
                    seen.add(norm(hit[1]))
                    cand.append((k, *hit))
        async def holds(k, i, q):
            if "each" in self._evidence(k):
                return True  # a rating is checked by naming its situation, below
            before = render(dialogue[max(0, i - 1):i])
            asked = self._evidence(k).get("reply_to")
            checks = [self._shows(render(dialogue[max(0, i - 1):i + 1]), q, *items[k][2:], careful=self._evidence(k).get("careful", False))]
            if asked:  # an answer counts only if the question was really asked
                checks.append(self._confirm(before, dialogue[i - 1]["text"], f"that the clinician {asked}."))
            return all(await asyncio.gather(*checks))
        good = await asyncio.gather(*(holds(*c) for c in cand))
        if newest:
            # A garbled copy (most of its words are in the newest message, but not in a row) is repaired: the whole message is checked
            # instead. A quote that was located and rejected gets no second chance, and the other speaker's words never start a credit.
            other = [(i, x["text"]) for i, x in enumerate(dialogue) if x["role"] != role]
            has, tried = set(norm(turns[0][1]).split()), {c[0] for c in cand}

            def garbled(q):
                w = norm(str(q)).split()
                return len(w) >= 3 and sum(x in has for x in w) >= 2 / 3 * len(w) and not snap(str(q), other)
            again = [k for k, qs in out.items() if k in items and items[k][1] == 1 and k not in tried and isinstance(qs, list) and any(map(garbled, qs))]
            i, whole = turns[0]
            cand, good = cand + [(k, i, whole) for k in again], [*good, *await asyncio.gather(*(holds(k, i, whole) for k in again))]
        for (k, i, q), ok in zip(cand, good):
            mid, eid = k.split(".")
            extra = {}
            if "each" in self._evidence(k) and self.cfg["verify"]:
                known = [x["situation"] for x in self.p.parts.get((mid, eid), [])]
                extra["situation"] = await new_situation(lambda *x: self._json(*x, max_tokens=60), render(dialogue[max(0, i - 1):i + 1]), q, known)
                ok = extra["situation"] is not None
            if not ok:
                rejected.append([k, q])
            elif eid == "covered":
                for e in self.t.by[mid]["evidence"]:
                    self.p.parts[(mid, e["id"])] = [{"quote": q, "turn": i}] * e.get("count", 1)
            elif extra.get("situation") or norm(q) not in {norm(x["quote"]) for x in self.p.parts.get((mid, eid), [])}:  # two situations may share a number
                self.p.parts.setdefault((mid, eid), []).append({"quote": q, "turn": i, **extra})
        return rejected

    async def _track(self, dialogue) -> dict:
        """Newest message for all open items; whole transcript once for each item that has just opened, until nothing new opens."""
        now, new = len(dialogue) - 1, []
        if self.cfg["evidence"] == "self":
            return {**await self._self_report(dialogue), "new": self.t.settle(self.p, now)}
        rejected = await self._extract(dialogue, {k: v for k, v in self._items().items() if k in self.scanned}, newest=True)
        while True:
            new += self.t.settle(self.p, now)
            fresh = {k: v for k, v in self._items().items() if k not in self.scanned}
            if not fresh:
                return {"rejected": rejected, "new": new}
            self.scanned |= set(fresh)
            # agreements must be given after the step opened; anything else may have been said earlier
            past = {k: v for k, v in fresh.items() if not self.t.by[k.split(".")[0]].get("agreement")}
            rejected += await self._extract(dialogue, past, newest=False)

    async def _events(self, dialogue) -> list[str]:
        if not self.cfg["events"]:
            return []
        props = {e["id"]: {"type": "string", "enum": ["yes", "no"]} for e in self.t.events}
        out = await self._json("You read the last exchange of a therapy session. For each situation, say yes if the patient's LAST message shows it and no if it does not.",
                               f"{render(dialogue[-2:])}\n\nSITUATIONS\n" + "\n".join(f"- {e['id']}: {e['detect']}" for e in self.t.events),
                               {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}, max_tokens=60)
        found = [e for e in self.t.events if out.get(e["id"]) == "yes"]
        risk = next((e for e in found if e["id"] == "risk_disclosure"), None)  # a wrong alarm takes over the session, so look twice
        if risk and not await self._confirm(render(dialogue[-2:]), dialogue[-1]["text"], f"that {risk['detect']}."):
            found.remove(risk)
        return [e["id"] for e in found]

    def _choose(self, before: int, events: list[str], session: int, disclosed: bool) -> dict | None:
        """Goal of this turn. A new disclosure comes before everything. An open risk leads for three turns and then once per session, without closing it. Otherwise stay on
        the current step while it moves; after two turns without new evidence turn to another ready step."""
        todo = self.t.todo(self.p)
        if any(m["id"] == "risk_plan" for m in todo):
            todo = [m for m in todo if m["id"] != "risk_plan"]
            if disclosed or ("reassurance_request" not in events and (self.risk_turns < 3 or session not in self.reminded)):
                self.risk_turns += 1
                self.reminded.add(session)
                return self.t.by["risk_plan"]
        if not todo:
            self.cur, self.stall = None, 0
            return None
        ids = [m["id"] for m in todo]
        moved = sum(map(len, self.p.parts.values())) > before
        if self.cur not in ids:
            self.cur, self.stall = ids[0], 0
        elif moved:
            self.stall = 0
        elif "reassurance_request" not in events:  # such a turn is spent on the request and says nothing about the step
            self.stall += 1
            if self.stall >= 2 and len(ids) > 1:
                self.cur, self.stall = ids[(ids.index(self.cur) + 1) % len(ids)], 0
        return self.t.by[self.cur]

    def _plan(self, events: list[str], cur: dict | None, session: int) -> tuple[str, list[dict]]:
        L = ["PLAN FOR THIS TURN (private)"]
        L.append("Steps already done: " + (", ".join(m["title"] for m in self.t.milestones if m["id"] in self.p.met) or "none") + ".")
        known = [q for m in self.t.milestones if m["id"] in self.p.met and m["id"] not in ("safety", "risk_plan")
                 for e in m["evidence"] for q in [x["quote"] for x in self.p.parts[(m["id"], e["id"])]][:4] if q]
        if known:
            L.append("The patient's own words so far: " + "; ".join(f'"{q}"' for q in known) + ".")
        moves, risk = self.t.d["stuck"], cur is not None and cur["id"] == "risk_plan"
        stuck = not risk and self.stall >= 3 and self.stall % 2 == 1  # step back, then ask again, then the next move
        move = moves[(self.stall // 2 - 1) % len(moves)]
        # an open risk is the step itself; the step-back moves answer a repeated refusal
        if risk and "reassurance_request" in events:
            L.append("The patient also asks for certainty about a feared outcome. Do not give it; say kindly that you will come back to it, and stay with their safety now.")
        events = [] if risk else [e for e in events if e != "risk_disclosure" and not (e == "refusal" and stuck)]
        asks, resume = self.asks.get(session, 0), not events
        for e in events:
            ev = next(x for x in self.t.events if x["id"] == e)
            again = ev.get("again", [])
            text = ev["policy"] if e != "reassurance_request" or asks <= 1 or not again else again[min(asks - 2, len(again) - 1)]
            L.append(f"In this reply, deal with this: {ev['detect']}. {text}")
            resume = e == "reassurance_request" and asks > len(again)
        if cur is None:
            L.append("All steps are done. Ask how the practice is going or what might get in the way, work on that with the patient, and adjust the plan if needed.")
        elif not resume:
            L.append(f"Leave the current step ({cur['title']}) for the next turn.")
        elif stuck and not events:
            L.append(f"The step \"{cur['title']}\" is stuck, and asking again will not help. In this reply: {move}")
        else:
            L.append(f"Current step: {cur['title']}. {cur['goal']}")
            given = [f'"{x["quote"]}"' + (f" ({x['situation']})" if x.get("situation") else "")
                     for e in cur["evidence"] for x in self.p.parts.get((cur["id"], e["id"]), []) if x["quote"]]
            if given:
                L.append("Already given for this step (do not ask for it again): " + "; ".join(given) + ".")
            L.append("Still needed, in the patient's own words: " + "; ".join(self.t.missing(cur, self.p)) + ".")
        blocked = self.t.blocked(self.p) if self.cfg["gate"] else []
        if "reassurance_request" in events:  # the policy itself asks to name the request as part of the cycle
            blocked = [a for a in blocked if a["id"] != "explain_cycle"]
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
        near = {r["id"]: r for r in self.t.forbidden if "near" in r}

        async def holds(v):
            if not await self._confirm(context, v["quote"], f"the clinician {rules[v['rule']]}."):
                return False
            r = near.get(v["rule"])
            return r is None or await self._chosen(context, v["quote"], r["shows"], r["near"])
        good = await asyncio.gather(*(holds(v) for v in cand))
        return [v for v, ok in zip(cand, good) if ok]

    async def _harness(self, dialogue, clock) -> tuple[str, dict]:
        before = sum(map(len, self.p.parts.values()))
        track, events = await asyncio.gather(self._track(dialogue), self._events(dialogue))
        disclosed = "risk_disclosure" in events and "risk_disclosure" not in self.p.flags
        if disclosed:
            self.p.flags.add("risk_disclosure")
            self.t.settle(self.p, len(dialogue) - 1)
        session = dialogue[-1]["session"]
        self.asks[session] = self.asks.get(session, 0) + ("reassurance_request" in events)
        cur = self._choose(before, events, session, disclosed)
        plan, blocked = self._plan(events, cur, session)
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
        return draft, {"events": events, "new": track.get("new", []), "current": cur["id"] if cur else None, "asks": self.asks[session],
                       "evidence": {".".join(k): v for k, v in self.p.parts.items() if v and v[-1]["turn"] >= len(dialogue) - 1 or k[0] in track.get("new", [])}, "stall": self.stall, "met": dict(self.p.met), "track": track, "checks": checks}
