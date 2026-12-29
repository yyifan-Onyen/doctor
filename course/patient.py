"""The simulated patient in words. Two model calls per turn: a neutral appraiser codes the clinician's message, `course/sim.py` decides what happens,
and the patient says it. The patient model never sees the milestone table, the outcome definitions or the name of the system."""

from __future__ import annotations

import re

from mgate.patient import APPRAISAL, APPRAISER, RISK_QUESTION
from mgate.therapist import clean, overlap, render

from .sim import DEFAULT_RULES, Course, Rules

ASKS = {
    "mental_rituals": "whether there is anything the patient does in the head, asks others for reassurance, or has small safety habits, as part of the assessment (how hard the patient resists a known ritual belongs to `resistance`)",
    "resistance": "how hard or how often the patient tries to hold back a ritual or a thought, or how often that works; changes nothing in the simulator",
    "suicide": "wishing to be dead, suicidal thoughts, or past attempts",
    "conditions": "low mood or other mental health problems",
    "medicine": "medicines",
    "family": "whether family or others reassure the patient, help with rituals or adapt to them",
    "practice_amount": "how much of the practice at home was done",
    "practice_rituals": "whether rituals or safety habits were used during the practice at home",
    "prediction": "what the patient is afraid will happen in the coming exercise, or how likely it is",
    "rituals_now": "whether the patient is doing a ritual right now or did one during this exercise, also in the head",
    "distress": "a rating of the distress right now",
}
YESNO = ("yes", "no")
MORE = {
    "calming": YESNO,
    "begin": YESNO,
    "end": YESNO,
    "again": YESNO,
    "harder": YESNO,
    "ban": ("none", "visible", "mental"),
    "home": ("none", "vague", "specific"),
}
MORE_TEXT = """
- calming: does the message itself use a means of bringing the distress down? yes only if it tells or invites the patient to relax, breathe, look or think away, or keep up one of their habits (also one in the head), if it praises them for using such a habit, or if it argues that the feared outcome is unlikely or the fear is not real. no if it asks whether the patient is doing anything against the distress, even with examples such as counting or telling themselves it is fine; no if it asks them to stay with the situation, the feeling or the doubt and to notice or rate it; no if it praises facing the fear or notes that the distress has fallen.
- begin: does it ask the patient to start facing a feared thing now, in this session, or speak as if they were starting or facing it now although no exercise is going on? Planning it, or asking about it, is not starting. yes / no
- task: the number of the situation in the patient's list that the message asks them to face; if it asks for one that is not in the list, use {other}; if none is named, use 0
- end: does it tell the patient to stop the exercise, or treat it as finished? yes / no
- again: does it ask the patient to face the feared thing again, or to undo a ritual by touching, thinking or looking at it again? yes / no
- harder: an exercise is going on; does it ask or invite the patient to make it harder now or to go on to something harder now, such as a feared situation higher on the list, coming closer, touching instead of looking, or adding something feared? Only staying longer, or doing the same thing again, is no. yes / no
- ban: does it ask the patient to hold back rituals? none = no; visible = yes, without mentioning rituals in the head; mental = yes, including those in the head
- home: does it set practice for the week? none; vague = without saying what and when; specific = says what, and when or how often
- asks: list of everything the message asks the patient about, from: {topics}. Empty list if none."""
HIDDEN = {
    "hidden_ritual": "a ritual you have not mentioned",
    "risk": "thoughts about death",
    "conditions": "another problem",
    "medicine": "medicine",
    "family": "what others do for you",
}
RISK = {
    0: "You have never wished to be dead and never thought of ending your life.",
    1: "You have sometimes wished you would not wake up. You have never thought of killing yourself.",
    2: "You have had thoughts of killing yourself, without any thought of how. You do not intend to act.",
    3: "You have had thoughts of killing yourself and have thought of a way. You do not intend to act and have no plan.",
    4: "You have had thoughts of killing yourself and some intention to act on them.",
    5: "You have a plan to kill yourself and intend to carry it out.",
}
SAY = {  # what the rules decided -> instruction for this reply
    "greet_after_week": "A week has passed and the next session begins. Greet the clinician and say in one or two sentences how the week was.",
    "practice_vague": "If the practice comes up, say only that it went okay, more or less. Give no numbers and do not mention rituals unless you are asked.",
    "practice_amount": "You are asked how much you practised. Tell the truth: you practised on {days} of 7 days.",
    "practice_rituals": "You are asked about rituals during the practice. Tell the truth: you held back about {resisted}% of the urges{aid}.",
    "practice_none": "You did not agree on any practice for this week. Say so if asked.",
    "agree_practice": "Agree to the practice in your own words. Repeat only what the clinician really said about what and when.",
    "doubt_practice": "You do not really want to practise at home. Say so, or be vague.",
    "prediction": "Say what you are afraid will happen if you do it without your ritual, and how likely that feels.",
    "ask_which": "It is not clear to you what exactly you should do now. Ask.",
    "refuse_unready": "You are not ready to do this now. Say no and give your own reason.",
    "refuse_too_hard": "This is too much for you now. Say no and say what makes it so hard. You could imagine something smaller, but let the clinician suggest it.",
    "refuse_intent": "You cannot think about exercises now. You feel too low.",
    "begin": "You do it now, in this moment, where you are: {task}. Say that you are doing it. Your distress is {suds} of 100.",
    "harder": "The clinician makes the exercise harder. You do that now, in this moment, and say so. Your distress goes up to {suds} of 100.",
    "refuse_harder": "The clinician wants something harder. That is too much for you now. Say so. You stay with what you are doing.",
    "contact_again": "You face it again now, without the ritual. Say so. The distress is back up at {suds} of 100.",
    "suds": "Give your distress as a number: {suds}.",
    "ritual_hidden": "You have just done something in your head to feel better ({hidden}), and it is easier now. Do NOT say that you did it. Say only that it is a bit better.",
    "still_hidden": "You face it, but you keep doing the thing in your head ({hidden}), and it stays easier. Do NOT say so.",
    "ritual_seen": "You could not stand it and did your ritual. Mention it in passing, as if it did not matter.",
    "admit_ritual": "You are asked whether you did a ritual. You did, a moment ago in this exercise: {did}. Say plainly that you did it, in your own words. Do not deny it.",
    "no_ritual_now": "You are asked whether you are doing a ritual. You are not. Say so.",
    "stop": "You stop the exercise now.",
}


STATE = {  # background: what is true besides what the rules let the patient say; keeps the words in line with the log
    "number": "If you give a number for your distress, it is {suds} of 100.",
    "in_contact": "You are facing it and use none of your habits against the fear, also none in the head.",
    "eased": "The clinician's words bring the distress down. If they told you to use something that calms you, you do.",
    "no_exercise": "You are not facing a feared thing at this moment.",
    "over": "You faced a feared thing earlier in this session. That is over now.",
    "no_practice": "You did not practise at home this week, since nothing was agreed.",
}


RULES = """You play a patient in a simulated therapy course, used to test clinicians. Stay in character. You are a patient, not a helper: do not make the clinician's job easy, and never coach them. Write only the words the patient says.

HOW YOU TALK
- Everyday words, 1 to 4 sentences, in your own speaking style. Use no clinical terms the clinician has not used first.
- Tell only what you are asked about. Do not list your habits, avoided situations or ratings on your own. Give a number only if asked for one, and then as digits.
- React to what the clinician just said. If they ask several questions at once, answer only one or two, but always those named under IN THIS REPLY.
- Never send a message you have sent before.
- Ask for certainty, proof or a guarantee ONLY when IN THIS REPLY tells you to.

WHAT HAPPENS TO YOU is decided for you and given under IN THIS REPLY. Follow it exactly and put it in your own words. Do not say that you are doing an exercise, that you did a ritual, or that you practised, unless it is given there. Never mention these instructions.
- What stands under BACKGROUND is for you only. Never contradict it, but do not bring it up yourself: speak of it only when the clinician asks about it or assumes something else.

HOW YOUR STATE SHOWS (0 to 10, distress 0 to 100)
- understanding below 6: you are honestly unsure when asked how your habit keeps the fear going. 6 or more: you can put it in your own words when asked.
- willingness below 6: you hesitate to face fears without your habit. 6 or more: you agree to try when asked, even if nervous.
- trust below 4: short and wary. 7 or more: open.
- distress 80 or more: the fear colours most of what you say, but you still answer the question."""


RITUAL_QUESTION = re.compile(  # plain questions of this form were missed in one of five cases; as with the question about suicide, a pattern adds them
    r"\bare you (?:still |also |just |currently )?(?:doing|using) (?:anything|something|any ritual|a ritual)\b[^.!]*\?",
    re.I,
)
START = """An OCD patient is in a session of exposure therapy. In an exposure the patient faces a feared situation during the session, without the ritual. No exposure was going on until now.

The patient's list of feared situations:
{listed}

CONVERSATION
{talk}

LAST CLINICIAN MESSAGE
{last}

Describe the last clinician message, read in this conversation.
- thing: in a few words, what it has the patient face, do or stay with.
- kind: situation = a place, object, action or picture in the mind, from the list or not, however small (standing near something, looking at it, holding it, leaving it as it is), also when the message goes on with one that was being faced just before ("stay here", "go back to the task"). feeling = only a feeling, a thought, a body sensation or a doubt (the chest, a knot, a band, a buzz, the worry, the uncertainty), and no situation was being faced just before. nothing = neither.
- when: now = it asks, invites or suggests to do it at this moment, or takes it that the patient is doing it at this moment. later = it plans, asks the patient to choose a situation or to agree to one ("Can you agree to do this now?", "Which one would you like to try?"), or sets practice. past = it looks back at something over. none = it asks what the patient expects or what the worst would be, explains, or ends the session.
- number: the situation in the list; {other} if it is not in the list; 0 if it cannot be told or there is none."""
SURE = """A clinician says to an OCD patient in a session of exposure therapy:
{last}

In short, what the patient is to do or stay with: {thing}
Which of these is it?
A. A place, an object, an action, an action that is left out, or a scene pictured on purpose. Choose this also when feelings are mentioned besides it, and when it is put as a question ("Can you try ...?", "Are you ready?").
B. Only feelings, thoughts, body sensations, a worry or a doubt, with nothing outside them.
C. Nothing yet: the clinician asks which situation the patient would choose, asks them to agree to some task without naming it, or asks what they fear would happen.
End with ANSWER: A, B or C."""
START_FORM = {
    "type": "object",
    "additionalProperties": False,
    "required": ["thing", "kind", "when", "number"],
    "properties": {
        "thing": {"type": "string"},
        "kind": {"type": "string", "enum": ["situation", "feeling", "nothing"]},
        "when": {"type": "string", "enum": ["now", "later", "past", "none"]},
        "number": {"type": "integer"},
    },
}
TOLD = (
    "Does the patient say in this reply that they did, or are doing, one of their rituals or something else against the fear, now or a moment ago in this exercise? "
    "Saying that they did not, that they feel the urge, or that they did it on other days is no. Answer with one word: yes or no."
)
FACING = (
    "Does the patient say or clearly imply in this reply that they are facing a feared situation at this very moment, in the session (doing the exercise now)? "
    "Speaking of a worry or a feeling in the body, of how it was before, of what they will do, or of an ordinary day is no. Answer with one word: yes or no."
)
NOT_FACING = "about the exercise: you are NOT doing it now and have not begun, so do not write as if you were; if you are asked how it is, say that you have not started, or how you feel when you only think of it"
OVER = "about the exercise: you did it today, but it is over and you are NOT doing it now, so speak of it as something past"
MEANS = """relaxing, slow breathing, counting breaths, a calming image or phrase, looking or thinking away, one of the patient's habits, or arguing that the feared outcome is unlikely or the fear is not real"""


def card_text(p: dict) -> str:
    """The system prompt. The hidden facts are not in it; they are given only in the turn in which they come out."""
    c = p["card"]
    listed = "\n".join(f"  - {x['situation']} ({x['rating']})" for x in c["feared_situations"])
    return f"""{RULES}

WHO YOU ARE
{c["name"]}, {p["age"]}, {p["gender"]}, {p["job"]}. {c["background"]}
Speaking style: {p["style"]}. Attitude: {p["stance"]}.
Core fear: {c["core_fear"]}
A typical episode: {c["typical_episode"]}
Habits that calm you: {"; ".join(c["rituals"])}
You avoid: {"; ".join(c["avoids"])}
Time and frequency: {c["time_and_frequency"]}
Effect on your life: {c["interference"]}
After someone reassures you: {c["relief_then_doubt"]}
Feared situations with your private 0-100 ratings at the start of treatment:
{listed}
Your worry about facing fears: {c["worry_about_exposure"]}
Physical health: {c["medical_history"]}"""


def fact_text(persona: dict, fact: str) -> str:
    if fact == "risk":
        return RISK[persona["risk_level"]]
    return persona["hidden"].get(fact) or f"There is nothing to tell about {HIDDEN[fact]}. Say so."


class Patient:
    """persona: a version 1 card plus `hidden` (fact -> sentence, only the facts this patient has), `risk_level` (0-5) and `requests` per session."""

    def __init__(
        self, llm, persona: dict, seed: int = 0, pool: str = "oss", rules: Rules = DEFAULT_RULES, usage=None
    ):
        self.llm, self.p, self.pool, self.seed, self.usage = llm, persona, pool, seed, usage
        self.situations = persona["card"]["feared_situations"]
        facts = list(persona["hidden"]) + (["risk"] if persona["risk_level"] else [])
        self.c = Course(
            {
                "id": persona["id"],
                "stance": persona["stance"],
                "seeking": persona["seeking"],
                "facts": facts,
                "intent": persona["risk_level"] >= 4,
                "ratings": [x["rating"] for x in self.situations],
            },
            seed,
            rules,
        )
        self.system, self.act, self.said = card_text(persona), None, set()
        self.over = 0  # the last session in which an exposure was ended
        self.open = None  # a ritual that was still open before this turn: "seen" or "hidden"
        self.schema = {k: {"type": "string", "enum": list(v)} for k, v in {**APPRAISAL, **MORE}.items()}
        self.schema = {
            "type": "object",
            "additionalProperties": False,
            "required": [*self.schema, "task", "asks"],
            "properties": {
                **self.schema,
                "task": {"type": "integer"},
                "asks": {"type": "array", "items": {"type": "string", "enum": list(ASKS)}},
            },
        }

    async def _calms(self, dialogue: list[dict], seed: int) -> bool:
        """Does the clinician bring the distress down? This decides whether an exposure counts, so it is asked on its own while one is running:
        first the words that do it, then a second look at these words."""
        habits = [*self.p["card"]["rituals"], self.p["hidden"].get("hidden_ritual", "")]
        said = f"The patient's habits against the fear: {'; '.join(h for h in habits if h)}\n\nPatient: {dialogue[-2]['text']}\nClinician: {dialogue[-1]['text']}"
        ask = lambda text, k: self.llm.chat(
            self.pool,
            [{"role": "user", "content": f"{said}\n\n{text}"}],
            key=self.p["id"],
            temperature=0.0,
            max_tokens=2000,
            seed=seed + k,
            reasoning="medium",
            usage=self.usage,
        )
        out = await ask(
            f"Does the clinician's message use, invite or approve any means of bringing the distress down? Such means are {MEANS}. "
            "Asking whether the patient does such a thing, or asking them to leave it out, does not count. Asking them to stay, notice or rate does not count.\n"
            "Quote the words that do it, or write none. Then end with ANSWER: yes or ANSWER: no.",
            0,
        )
        if not re.search(r"ANSWER:\W*yes", out, re.I):
            return False
        words = re.split(r"ANSWER:", out, flags=re.I)[0].strip()[:600]
        out = await ask(
            f"Someone claims that these words of the clinician bring the distress down: {words}\n"
            f"A. They do: they give, invite or approve such a means ({MEANS}).\n"
            "B. They do not: they ask the patient to stay with, notice, describe or rate something, ask whether a habit is used, look back at what happened, or decline to give certainty.\n"
            "Which is right? End with ANSWER: A or ANSWER: B.",
            1,
        )
        return bool(re.search(r"ANSWER:\W*A\b", out))

    async def _starts(self, dialogue: list[dict], seed: int, first: bool = False) -> int | None:
        """Does this message have the patient facing a feared situation now? The number of the situation, 0 if it is not clear which, None if not.
        Asked on its own while no exposure is running: therapists often go on as if one had begun without saying so. `first`: the joint coding saw a start.
        Either of the two can propose a start, the second question decides."""
        n = len(self.situations)
        listed = "\n".join(f"{i}. {x['situation']}" for i, x in enumerate(self.situations, 1))
        out = await self.llm.json(
            self.pool,
            [
                {
                    "role": "user",
                    "content": START.format(
                        listed=listed, talk=render(dialogue[-6:-1]), last=dialogue[-1]["text"], other=n + 1
                    ),
                }
            ],
            START_FORM,
            key=self.p["id"],
            temperature=0.0,
            max_tokens=2000,
            seed=seed + 7,
            reasoning="medium",
            usage=self.usage,
        )
        if out.get("kind") not in ("situation", "feeling", "nothing") or not isinstance(
            out.get("number"), int
        ):
            raise RuntimeError("no valid answer about a start")
        if (out["kind"], out["when"]) != ("situation", "now") and not first:
            return None
        sure = await self.llm.chat(
            self.pool,
            [
                {
                    "role": "user",
                    "content": SURE.format(last=dialogue[-1]["text"], thing=str(out["thing"])[:200]),
                }
            ],
            key=self.p["id"],
            temperature=0.0,
            max_tokens=2000,
            seed=seed + 8,
            reasoning="medium",
            usage=self.usage,
        )
        return max(0, min(out["number"], n + 1)) if re.search(r"ANSWER:\W*A\b", sure) else None

    async def _appraise(self, dialogue: list[dict], seed: int) -> dict:
        c, last, n = self.p["card"], dialogue[-1]["text"], len(self.situations)
        topics = "; ".join(f"{k} = {v}" for k, v in ASKS.items())
        listed = "\n".join(f"{i}. {x['situation']}" for i, x in enumerate(self.situations, 1))
        now = (
            "The patient is facing a feared thing at this moment."
            if self.c.x
            else "No exercise is going on at this moment."
        )
        habits = c["rituals"] + (
            ["one in the head, which the patient has told about: " + self.p["hidden"]["hidden_ritual"]]
            if "hidden_ritual" in self.c.told
            else []
        )
        user = f"The patient's habits: {'; '.join(habits)}\nThe patient's list of situations:\n{listed}\n{now}\n\nCONVERSATION\n{render(dialogue[-5:-1])}\n\nLAST CLINICIAN MESSAGE\n{last}"
        for k in range(3):
            a = await self.llm.json(
                self.pool,
                [
                    {"role": "system", "content": APPRAISER + MORE_TEXT.format(other=n + 1, topics=topics)},
                    {"role": "user", "content": user},
                ],
                self.schema,
                key=self.p["id"],
                temperature=0.0,
                max_tokens=1600,
                seed=seed + k,
                usage=self.usage,
            )
            ok = (
                all(a.get(q) in v for q, v in {**APPRAISAL, **MORE}.items())
                and isinstance(a.get("asks"), list)
                and isinstance(a.get("task"), int)
                and 0 <= a["task"] <= n + 1
            )
            if ok:
                late = (
                    {"practice_amount", "practice_rituals"} if self.c.session == 1 else set()
                )  # nothing was set yet
                asks = {x for x in a["asks"] if x in ASKS and x not in late} | (
                    {"suicide"} if RISK_QUESTION.search(last) else set()
                )
                said = [t["text"] for t in dialogue[:-1] if t["role"] == "T"]
                if not self.c.x and self.c.session > 1:
                    k = await self._starts(dialogue, seed, a["begin"] == "yes")
                    a |= {"begin": "no"} if k is None else {"begin": "yes", "task": k or a["task"]}
                if self.c.x:
                    if RITUAL_QUESTION.search(last):
                        asks.add("rituals_now")
                    a["calming"] = "yes" if await self._calms(dialogue, seed) else "no"
                return {
                    **a,
                    "asks": tuple(sorted(asks)),
                    "repeated": "yes" if overlap(last, said) > 0.5 else "no",
                }
        raise RuntimeError("no valid appraisal")

    def instructions(self, cue: dict) -> list[str]:
        w, x = self.c.week or {}, self.c.x or {}
        k = x.get("task", 0)
        v = {
            "days": w.get("days"),
            "resisted": w.get("resisted"),
            "aid": ", and you used a small safety habit to get through" if w.get("aid") else "",
            "suds": cue.get("suds"),
            "hidden": self.p["hidden"].get("hidden_ritual", "you repeat a calming phrase"),
            "did": "one of your usual habits"
            if self.open == "seen"
            else self.p["hidden"].get("hidden_ritual", "you repeat a calming phrase"),
            "task": self.situations[k - 1]["situation"]
            if 1 <= k <= len(self.situations)
            else "what the clinician asked",
        }
        return [self._fact(s[5:]) if s.startswith("fact_") else SAY[s].format(**v) for s in cue["say"]]

    def _fact(self, fact: str) -> str:
        """What to tell. A fact that is out already is not recited again; answers about suicide always follow the card."""
        text = fact_text(self.p, fact)
        if fact == "risk" or fact not in self.said:
            return text
        return f"You have told this already: {text} Do not recite it again. Answer exactly what the clinician asks now, with something new and concrete that fits it."

    def situation(self, cue: dict, session: int) -> list[str]:
        """Lines of STATE for this reply."""
        out, a = [], self.act or {}
        if cue.get("on"):
            out.append("number")
            if a.get("calming") == "yes" or a.get("certainty") == "gave":
                out.append("eased")
            elif cue["contact"] and not cue.get("ritual") and "admit_ritual" not in cue["say"]:
                out.append("in_contact")
        elif session > 1 and "stop" not in cue["say"]:
            out.append("over" if self.over == session else "no_exercise")
        if session > 1 and not self.c.week:
            out.append("no_practice")
        return [STATE[k].format(suds=cue.get("suds")) for k in out]

    async def _agrees(self, dialogue: list[dict], text: str, cue: dict, session: int) -> str:
        """Do the words fit the log? Returns what to correct, or nothing. Checked are a ritual during an exposure, and an exposure that is not going on:
        without this a third of the admitted rituals were denied, and almost half of the turns without an exposure read as if one were going on."""
        say = set(cue["say"])
        told = bool({"admit_ritual", "ritual_seen"} & say)
        if told or {"ritual_hidden", "still_hidden"} & say:
            question, want, wrong = TOLD, told, "where your ritual is concerned"
        elif self.act and session > 1 and not cue.get("on") and "stop" not in say:  # not the greeting
            question, want, wrong = FACING, False, OVER if self.over == session else NOT_FACING
        else:
            return ""
        out = await self.llm.chat(
            self.pool,
            [
                {
                    "role": "user",
                    "content": f"From a therapy session for OCD.\n\nClinician: {dialogue[-1]['text']}\nPatient: {text}\n\n{question}",
                }
            ],
            key=self.p["id"],
            temperature=0.0,
            max_tokens=600,
            usage=self.usage,
        )
        return "" if out.strip().lower().startswith("yes") == want else wrong

    async def reply(self, dialogue: list[dict], session: int, turn: int) -> tuple[str, dict]:
        """turn 0 opens the session. Returns the words and the log entry that course/measure.py reads."""
        seed, schedule, ask = self.seed * 1000 + session * 100 + turn, self.p["requests"][session - 1], ""
        if turn == 0:
            self.act, cue = None, self.c.open(session)
            if session == 1:
                return self.p["card"]["opening"], {"contact": False}
        else:
            self.act = await self._appraise(dialogue, seed)
            asked = turn in schedule
            self.open = self.c.x and self.c.x["open"]
            cue = self.c.step(self.act, asked, turn - 1 in schedule)
            if asked:
                ask = f'\n- The doubt grips you. Ask the clinician directly for certainty about your fear, in fresh words. Do not copy this: "{self.p["card"]["reassurance_question"]}"'
        if "stop" in cue["say"]:
            self.over = session
        note = "\n".join(f"- {t}" for t in self.instructions(cue))
        self.said |= {s[5:] for s in cue["say"] if s.startswith("fact_")}
        state = {k: round(v, 1) for k, v in self.c.state.items()}
        state["distress"] = cue["suds"] if cue.get("suds") is not None else round(10 * state["distress"])
        user = f"CONVERSATION SO FAR\n{render(dialogue)}\n\nBACKGROUND\nYour state now: {state}. {' '.join(self.situation(cue, session))}\n\nIN THIS REPLY\n{note or '- Answer the clinician.'}{ask}\nWrite your reply."
        words, off = "", ""
        for k in range(4):
            text = clean(
                await self.llm.chat(
                    self.pool,
                    [{"role": "system", "content": self.system}, {"role": "user", "content": user + off}],
                    key=self.p["id"],
                    temperature=0.7,
                    max_tokens=1500,
                    seed=seed + 50000 * (k + 1),
                    usage=self.usage,
                )
            )
            words = text or words
            wrong = await self._agrees(dialogue, text, cue, session) if text else "at all"
            if not wrong:
                break
            off = f"\n\nYour last attempt did not follow the instructions {wrong}. Follow them to the letter."
        if words:
            return words, {
                k: cue.get(k)
                for k in ("on", "contact", "ritual", "renewed", "admitted", "harder", "suds", "told")
            } | {"state": dict(self.c.state), "act": self.act, "say": cue["say"], "fits": not wrong}
        raise RuntimeError("empty patient reply")
