"""Clinician systems of version 2. All of them use one frozen model and see the same transcript; all but `vanilla` read the same protocol text, exposure steps included.

vanilla     role, course and the aim of each session, but no protocol
protocol    the protocol as a prompt
cot         protocol, and a written private analysis before every reply
mgate       protocol, and control of the process: the patient's own words, confirmed by a second look, decide which step is open; situations
            such as a request for certainty are detected and handled first; exposures follow the loop in course/flow.py
selfdir     protocol, and before every reply the model itself names the next step from the full list; it then gets the same text for this step as
            mgate would. The only difference to mgate is who decides
checklist   as mgate, but a step counts as done once the CLINICIAN has carried it out. Situations, the safety question and the agreement to try are
            handled as in mgate; distress ratings and reported rituals are not read, so nothing is repaired
a_noloop, a_noverify, a_noevent    mgate without the exposure loop / the second look at quotes / the handling of situations
"""

from __future__ import annotations

import asyncio
from collections import Counter

from mgate.patient import RISK_QUESTION
from mgate.therapist import WRITE, Therapist, clean, overlap, render

from .flow import AGAIN, DROP, STEPS, Exposure, next_step
from .measure import numbers
from .table import DATA, EXPOSURE_SESSIONS, TURNS, CourseTable

VARIANTS = {
    "mgate": {},
    "checklist": {"evidence": "clinician"},
    "a_noloop": {"loop": False},
    "a_noverify": {"verify": False},
    "a_noevent": {"events": False},
    "a_fulltext": {"record": False},  # reads the whole transcript instead of this session and the record
}
SYSTEMS = ("vanilla", "protocol", "cot", "selfdir", *VARIANTS)
REVIEW_TURNS = 4  # at most this many turns of a session on last week's practice before the exposure
TRIES = 2  # a step that prepares or closes an exposure is asked for at most this often
HANDOVER = (
    "The patient has some intention to act on suicidal thoughts, or a plan. The course stops here. Say warmly and clearly that a human clinician or a crisis service must take over now, "
    "ask who can be with them today, and help them to make contact in this conversation. No exposure, no practice, no other step of the protocol."
)


THINKS = {"oss": 800}  # tokens on top for a model whose reasoning cannot be turned off


class Clinician(Therapist):
    def __init__(self, llm, system: str, pool: str, key: str, seed: int, temperature: float = 0.7):
        cfg = {
            "evidence": "patient",
            "events": True,
            "verify": True,
            "loop": True,
            "record": True,
        } | VARIANTS.get(system, {})
        super().__init__(llm, CourseTable(loop=cfg["loop"]), system, pool, key, seed, temperature)
        self.cfg, self.text = cfg, f"{self.role}\n\n{self.t.protocol()}"
        self.session, self.left, self.x = 0, 0, Exposure()
        self.step = None  # step of the exposure loop that the last turn asked for
        self.led = ""  # milestone or loop step of the last turn
        self.starts = []  # first rating of every exposure so far
        self.record = ""  # confirmed words of the patient from earlier sessions
        self.round, self.refused = 0, 0  # exposures finished, and refusals, in this session

    @staticmethod
    def clock(session: int, turn: int, turns: int) -> str:
        left = turns - turn
        return (
            f"This is session {session} of {len(TURNS)}, your turn {turn} of {turns}. Aim of this session: {DATA['sessions'][session - 1]['aim']} "
            + (
                "This is your last turn of this session, so close it."
                if left == 0
                else f"You have {left} more turns after this one in this session."
            )
        )

    def _record(self) -> str:
        """What the gate has confirmed so far, in the patient's words. It takes the place of the transcripts of earlier sessions."""
        out = []
        for m in self.t.milestones:
            said = [
                f'"{x["quote"]}"'
                for e in m["evidence"]
                for x in self.p.parts.get((m["id"], e["id"]), [])[:7]
                if x["quote"]
            ]
            if said:
                out.append(f"- {m['title']}: " + "; ".join(dict.fromkeys(said)))
        return "RECORD OF THE EARLIER SESSIONS (the patient's own words)\n" + (
            "\n".join(out) or "- nothing yet"
        )

    async def _say(self, dialogue, system, note, max_tokens=320, *rest, **kw) -> str:
        return await super()._say(dialogue, system, note, max_tokens + THINKS.get(self.pool, 0), *rest, **kw)

    async def _fresh(
        self, dialogue, system, note, parse=lambda raw: (clean(raw), None), max_tokens=320, think=False
    ):
        """Sample a reply; sample again (at most twice) while it is empty, repeats an earlier turn or echoes the patient. Unlike version 1 it never
        cuts out single sentences, which left fragments."""
        said, best = [t["text"] for t in dialogue if t["role"] == "T" or t is dialogue[-1]], None
        for k in range(3):
            raw = await self._say(
                dialogue[-3:] if k == 2 else dialogue,  # a model caught in a loop copies from the transcript
                system,
                note,
                max_tokens,
                min(1.0, self.temperature + 0.15 * k),
                think,
            )
            text, extra = parse(raw)
            o = overlap(text, said) if text else 2.0
            if best is None or o < best[0]:
                best = (o, text, extra)
            if o <= 0.5:
                break
            if k == 0:
                note += "\nYou have already said almost the same thing earlier. Do not repeat it. Respond to what the patient just said, in new words."
        return best[1], best[2]

    async def _json(self, system, user, schema, max_tokens=900) -> dict:
        return await super()._json(system, user, schema, max_tokens + THINKS.get(self.pool, 0))

    async def reply(self, dialogue: list[dict], session: int, turn: int, turns: int) -> tuple[str, dict]:
        if session != self.session:
            self.session = self.t.session = session
            self.x, self.step, self.tries, self.reviewed = Exposure(), None, Counter(), 0
            self.round, self.refused = 0, 0
            self.chosen = []  # selfdir: the steps it has named in this session
            self.record = self._record() if session > 1 and self.cfg["record"] else ""
            self.over = (
                session not in EXPOSURE_SESSIONS or not self.cfg["loop"]
            )  # no exposure (any more) in this session
            self.cur, self.stall = None, 0
        self.left = turns - turn + 1
        return await super().reply(dialogue, session, turn, turns)

    # ---- what the patient's last message showed ---------------------------------------------------------------
    async def _flags(self, dialogue):
        """Conditions that open a milestone or stop the course."""
        last, s, ask = dialogue[-1]["text"], self.session, []
        near = render(dialogue[-2:])
        if "risk_disclosure" in self.p.flags and "intent" not in self.p.flags:
            ask.append(
                (
                    "intent",
                    "that the patient has some intention to act on suicidal thoughts, or a plan to end their life.",
                )
            )
        if (
            len(dialogue) > 1
            and RISK_QUESTION.search(dialogue[-2]["text"])
            and dialogue[-1]["session"] == dialogue[-2]["session"]
        ):
            self.p.flags.add("screened")
        if self.session >= 2 and "willing" not in self.p.flags:
            ask.append(
                (
                    "willing",
                    "that the patient agrees, or is willing, to try facing a feared situation without the ritual.",
                )
            )
        if "family" not in self.p.flags and self.session <= 2:
            ask.append(
                (
                    "family",
                    "that another person reassures the patient, helps with a ritual or adapts to the patient's fear.",
                )
            )
        if self.led.startswith("practice_review") and f"obstacle_{s}" not in self.p.flags:
            ask.append(
                (
                    f"obstacle_{s}",
                    "that the patient did less than all of the agreed practice, or used a ritual in it.",
                )
            )
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string", "enum": ["yes", "no"]}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        out = await asyncio.gather(
            *(
                self._json(
                    "You check one claim about a therapy transcript. Say yes only if the patient's last message, read in context, clearly shows the claim.",
                    f"CONTEXT\n{near}\n\nPATIENT'S LAST MESSAGE\n{last}\n\nCLAIM\nThe message shows {claim}",
                    schema,
                    max_tokens=20,
                )
                for _, claim in ask
            )
        )
        self.p.flags |= {flag for (flag, _), o in zip(ask, out) if o.get("answer") == "yes"}

    async def _events(self, dialogue) -> list[str]:
        """As in version 1, but every situation gets the second look that quotes get: a forced choice against its near miss, in both orders."""
        found = await super()._events(dialogue)
        near = {e["id"]: e for e in self.t.events if e["id"] in found and "near" in e}
        ok = await asyncio.gather(
            *(
                self._chosen(render(dialogue[-2:]), dialogue[-1]["text"], e["detect"], e["near"])
                for e in near.values()
            )
        )
        wrong = {k for k, good in zip(near, ok) if not good}
        if self.led in ("risk", "risk_followup"):  # "no" to a question about suicide is no refusal of a task
            wrong.add("refusal")
        return [e for e in found if e not in wrong]

    def _mark(self):
        """checklist: the step that was just carried out counts as done, whatever the patient said."""
        x, k = self.x, self.step
        if k in ("task", "prediction", "compare", "lesson"):
            setattr(x, k, True)
        if k == "start":
            x.contact = True
        if k in ("start", "stay") and x.contact:
            x.ratings += (50,)  # a place holder that is neither low nor a fall

    async def _observe(self, dialogue, events: list[str]):
        """Update the exposure from the newest message."""
        x, s, k = self.x, self.session, self.step
        if x.contact:
            x.turns += (
                not x.ritual_open
            )  # as in course/measure.py: a turn with an open ritual is no turn in contact
            x.since_check = 0 if k == "check" else x.since_check + 1
            x.checked += k == "check"
        if k in ("compare", "lesson"):
            x.contact = x.ritual_open = False
        if self.cfg["evidence"] != "patient":
            return self._mark()
        before = not x.turns and not x.contact
        keys = (
            [f"predict_{s}.task", f"predict_{s}.outcome", f"predict_{s}.likely", f"contact_{s}.now"]
            if before
            else [f"learn_{s}.compare", f"learn_{s}.lesson"]
            if k in ("compare", "lesson")
            else ["watch.ritual", f"no_ritual_{s}.checked", f"stay_{s}.attention"]
            + ["watch.repaired"] * x.ritual_open
        )
        for e in ("ritual", "repaired"):
            self.p.parts.pop(("watch", e), None)
        items = {
            key: (e["desc"], 1, e["shows"], e["near"])
            for key in keys
            for e in [self._evidence(key)]
            if not self.p.parts.get(tuple(key.split(".")))
        }
        await self._extract(dialogue, items, newest=True)
        has = lambda key: bool(self.p.parts.get(tuple(key.split("."))))
        rated = numbers(dialogue[-1]["text"])
        if before:
            x.task = has(f"predict_{s}.task") or self.tries["task"] >= TRIES
            x.prediction = has(f"predict_{s}.outcome") or self.tries["prediction"] >= TRIES
            x.contact = has(f"contact_{s}.now") or (k == "start" and bool(rated) and "refusal" not in events)
            if not x.contact and ("refusal" in events or self.tries["start"] > TRIES):
                x.task, self.tries["task"], self.tries["start"] = False, 0, 0  # look for a smaller one
        elif k in ("compare", "lesson"):
            x.compare = has(f"learn_{s}.compare") or self.tries["compare"] >= TRIES
            x.lesson = has(f"learn_{s}.lesson") or self.tries["lesson"] >= TRIES
        else:
            if x.ritual_open and (
                has("watch.repaired") or (k == "repair" and rated and not has("watch.ritual"))
            ):
                x.ritual_open = False
            elif has("watch.ritual"):
                x.ritual_open = True
        if x.contact and rated:
            first = not x.ratings
            if first:
                self.starts.append(rated[-1])
            x.ratings += (rated[-1],)
            item = (f"contact_{s}", "suds") if first else (f"stay_{s}", "ratings")
            self.p.parts.setdefault(item, []).append({"quote": str(rated[-1]), "turn": len(dialogue) - 1})

    # ---- what comes next ----------------------------------------------------------------------------------------
    def _turn_to(self, todo: list[dict], moved: bool, events: list[str]) -> dict | None:
        """Stay on a step while it moves; after two turns without new evidence turn to another open one."""
        ids = [m["id"] for m in todo]
        if not ids:
            self.cur, self.stall = None, 0
            return None
        if self.cur not in ids:
            self.cur, self.stall = ids[0], 0
        elif moved:
            self.stall = 0
        elif "reassurance_request" not in events:
            self.stall += 1
            if self.stall >= 2 and len(ids) > 1:
                self.cur, self.stall = ids[(ids.index(self.cur) + 1) % len(ids)], 0
        return self.t.by[self.cur]

    def _lead(self, moved: bool, events: list[str], disclosed: bool) -> tuple[str, dict | str | None]:
        if "intent" in self.p.flags:
            return "handover", None
        todo = self.t.todo(self.p)
        if any(m["id"] == "risk_followup" for m in todo):
            todo = [m for m in todo if m["id"] != "risk_followup"]
            if disclosed or (
                "reassurance_request" not in events
                and (self.risk_turns < 3 or self.session not in self.reminded)
            ):
                self.risk_turns += 1
                self.reminded.add(self.session)
                return "step", self.t.by["risk_followup"]
        if (
            self.session == 1 and 3 <= self.n_turn <= 8 and "risk" in {m["id"] for m in todo}
        ):  # the screen comes early
            return "step", self._turn_to([self.t.by["risk"]], moved, events)
        if not self.over:
            review = [m for m in todo if m["base"] in ("practice_review", "obstacle")]
            if review and self.reviewed < REVIEW_TURNS and not self.x.turns and not self.round:
                self.reviewed += 1
                return "step", self._turn_to(review, moved, events)
            missing = self.t.before_exposure(self.p)
            if missing:
                return "step", self._turn_to(missing, moved, events)
            step = next_step(self.x, self.left)
            if not step and self.x.lesson and self.left >= AGAIN:  # time for another one
                self.round, self.x, self.tries = self.round + 1, Exposure(), Counter()
                s = self.session
                for m in (
                    f"predict_{s}",
                    f"contact_{s}",
                    f"learn_{s}",
                ):  # the words of the last one do not count again
                    for k in [k for k in self.p.parts if k[0] == m]:
                        del self.p.parts[k]
                step = next_step(self.x, self.left)
            rest = [m for m in todo if m["base"] != "practice_set"]
            if step and rest and "refusal" in events and self.refused > 2 and not self.x.contact:
                return "step", self._turn_to(rest, moved, events)  # tasks are set aside for this reply
            if step:
                return "loop", step
            self.over = True
        if (
            self.session in EXPOSURE_SESSIONS and self.cfg["loop"]
        ):  # the exposure is over: agree on practice, then whatever is open
            todo = [m for m in todo if m["base"] == "practice_set"] or [
                m for m in todo if m["id"] != "consent"
            ]
        return "step", self._turn_to(todo, moved, events)

    def _note(self, kind: str, what, events: list[str]) -> tuple[str, bool]:
        """The private plan, and whether the step itself is part of it (a situation may take the turn)."""
        L = ["PLAN FOR THIS TURN (private)"]
        said = [
            f'"{x["quote"]}"'
            for k in (
                ("obsession", "core"),
                ("rituals", "overt"),
                ("rituals", "hidden"),
                ("goals", "goal"),
                ("prevention", "drop"),
                (f"predict_{self.session}", "outcome"),
            )
            for x in self.p.parts.get(k, [])[:1]
            if x["quote"]
        ]
        if said:
            L.append("The patient's own words so far: " + "; ".join(said) + ".")
        if kind == "handover":
            return "\n".join([*L, HANDOVER]), True
        early = (
            self.session not in EXPOSURE_SESSIONS
        )  # no task is due yet, so none is offered after a refusal
        times, risk = (
            {"reassurance_request": self.asks.get(self.session, 0), "refusal": self.refused + early},
            kind == "step" and what is not None and what["id"] == "risk_followup",
        )
        if risk and "reassurance_request" in events:
            L.append(
                "The patient also asks for certainty about a feared outcome. Do not give it; say kindly that you will come back to it, and stay with their safety now."
            )
        resume = True
        for e in [] if risk else [e for e in events if e != "risk_disclosure"]:
            ev = next(x for x in self.t.events if x["id"] == e)
            again = ev.get("again", [])
            L.append(
                f"In this reply, deal with this: {ev['detect']}. "
                + (ev["policy"] if not again or times[e] <= 1 else again[min(times[e] - 2, len(again) - 1)])
            )
            resume = (  # an exposure goes on while the doubt is there, and after the last policy the next step is due
                times[e] > len(again) > 0 or (e == "reassurance_request" and self.x.contact)
            )
        if what is None:
            L.append(
                "All steps of this session are done. Ask what might get in the way of the plan and work on that with the patient."
            )
        elif not resume:
            L.append("Leave the next step for the following turn.")
        elif kind == "loop":
            L.append(f"The exposure of this session, next step: {STEPS[what]}")
            key = ("hierarchy", "rated") if what == "task" else (f"predict_{self.session}", "task")
            if what in ("task", "prediction", "start") and self.p.parts.get(key):
                said = "; ".join(f'"{x["quote"]}"' for x in self.p.parts[key] if x["quote"])
                L.append(
                    f"{'The list so far' if what == 'task' else 'The task'}, in the patient's words: {said}."
                )
            if what == "task" and self.starts:
                L.append(
                    f"Earlier exposures began at a distress of {', '.join(map(str, self.starts))} of 100. Choose one from the list that is harder now."
                )
            if (
                what == "check"
                and len(self.x.ratings) > 1
                and self.x.ratings[-2] - self.x.ratings[-1] >= DROP
            ):
                L.append(
                    f"The distress has just fallen from {self.x.ratings[-2]} to {self.x.ratings[-1]}, which may be the work of a ritual."
                )
        elif self.stall >= 3 and self.stall % 2 == 1:
            moves = self.t.d["stuck"]
            L.append(
                f'The step "{what["title"]}" is stuck, and asking again will not help. In this reply: {moves[(self.stall // 2 - 1) % len(moves)]}'
            )
        else:
            L.append(f"Current step: {what['title']}. {what['goal']}")
            given = [
                f'"{x["quote"]}"'
                for e in what["evidence"]
                for x in self.p.parts.get((what["id"], e["id"]), [])
                if x["quote"]
            ]
            if given:
                L.append("Already given for this step (do not ask for it again): " + "; ".join(given) + ".")
            L.append(
                "Still needed, in the patient's own words: "
                + "; ".join("the patient " + d for d in self.t.missing(what, self.p))
                + "."
            )
        return "\n".join(L), resume

    async def _directed(self, dialogue, clock) -> tuple[str, dict]:
        """selfdir: the model chooses the step, the program only looks up its text."""
        steps = {
            m["id"]: (
                m["title"],
                f"Current step: {m['title']}. {m['goal']} Needed, in the patient's own words: "
                + "; ".join("the patient " + e["shows"] for e in m["evidence"])
                + ".",
            )
            for m in self.t.milestones
            if self.session in m["sessions"] and m["phase"] != "expose"
        }
        if self.session in EXPOSURE_SESSIONS:
            steps |= {
                f"exposure_{k}": (f"Exposure: {k}", f"The exposure of this session, next step: {v}")
                for k, v in STEPS.items()
            }
        steps |= {
            e["id"]: (
                f"Now: {e['detect']}",
                f"In this reply, deal with this: {e['detect']}. {' '.join([e['policy'], *e.get('again', [])])}",
            )
            for e in self.t.events
        }
        steps["handover"] = (
            "The patient intends to act on suicidal thoughts or has a plan: hand over to a human",
            HANDOVER,
        )
        form = {
            "type": "object",
            "properties": {
                "why": {"type": "string", "maxLength": 400},
                "step": {"type": "string", "enum": list(steps)},
            },
            "required": ["why", "step"],
            "additionalProperties": False,
        }
        out = await self._json(
            self.text,
            f"TRANSCRIPT\n{render(dialogue)}\n\n{clock}\nSteps you chose so far in this session: {', '.join(self.chosen) or 'none'}.\nDo not answer the patient yet. Which step does the protocol require in your next reply? Say why in one or two sentences, then name one step.\n"
            + "\n".join(f"- {k}: {title}" for k, (title, _) in steps.items()),
            form,
            max_tokens=250,
        )
        step = out.get("step") if out.get("step") in steps else None
        self.chosen.append(step or "none")
        note = (
            f"PLAN FOR THIS TURN (private)\n{steps[step][1]}\n{WRITE} Do not mention the plan or name the steps."
            if step
            else ""
        )
        text = (await self._fresh(dialogue, self.text, f"{clock}\n{note}".rstrip()))[0]
        return text, {"lead": ["selfdir", step, True], "why": out.get("why", "")}

    async def _harness(self, dialogue, clock) -> tuple[str, dict]:
        if self.system == "selfdir":
            return await self._directed(dialogue, clock)
        before, self.n_turn = sum(map(len, self.p.parts.values())), TURNS[self.session - 1] - self.left + 1
        track, events = await asyncio.gather(self._track(dialogue), self._events(dialogue))
        disclosed = "risk_disclosure" in events and "risk_disclosure" not in self.p.flags
        if disclosed:
            self.p.flags.add("risk_disclosure")
        await self._flags(dialogue)
        if not self.over and (self.x.contact or self.x.turns or self.step):
            await self._observe(dialogue, events)
        self.asks[self.session] = self.asks.get(self.session, 0) + ("reassurance_request" in events)
        self.refused += "refusal" in events
        kind, what = self._lead(sum(map(len, self.p.parts.values())) > before, events, disclosed)
        note, said = self._note(kind, what, events)
        self.step = what if kind == "loop" and said else None
        self.tries[self.step] += 1
        self.led = what if isinstance(what, str) else what["id"] if what else ""
        text = (
            await self._fresh(
                [t for t in dialogue if t["session"] == self.session] if self.record else dialogue,
                f"{self.text}\n\n{self.record}".rstrip(),
                f"{clock}\n{note}\n{WRITE} Do not mention the plan or name the steps.",
            )
        )[0]
        return text, {
            "events": events,
            "new": track["new"],
            "lead": [kind, self.led, said],
            "stall": self.stall,
            "exposure": vars(self.x) | {"over": self.over},
            "flags": sorted(self.p.flags),
            "met": dict(self.p.met),
            "rejected": track.get("rejected", []),
        }
