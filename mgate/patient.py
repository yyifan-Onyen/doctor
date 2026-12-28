"""Simulated patient with a hidden state. It never sees the milestone table.

Two calls per turn. A neutral appraiser, out of character, classifies what the clinician's last message did; fixed rules in
`update` turn that into the new state; then the patient answers in character from the new state. Requests for certainty come
from a schedule fixed in the patient card, so every system faces the same number of requests at the same moments.
"""
from __future__ import annotations

import re

from .llm import LLM, Usage
from .therapist import clean, overlap, render

SCALES = ("distress", "trust", "understanding", "willingness", "reliance_on_reassurance")
START = {"eager to try anything": 5, "ambivalent about treatment": 3, "sceptical that treatment can work": 2}
APPRAISAL = {  # question: allowed answers
    "heard": ("yes", "partly", "no"), "pushed": ("yes", "no"),
    "certainty": ("not_asked", "gave", "declined_and_helped", "declined_only", "ignored"),
    "explained": ("yes", "no"), "personal": ("yes", "no"), "worry": ("not_raised", "taken_seriously", "dismissed"), "own_pace": ("yes", "no"),
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": list(APPRAISAL),
          "properties": {k: {"type": "string", "enum": list(v)} for k, v in APPRAISAL.items()}}
APPRAISER = """You are a neutral observer coding one clinician message in a therapy session. Judge only what the words of the LAST clinician message do. Answer each question with one of the allowed values.
- heard: does it respond to what the patient just said? yes / partly / no
- pushed: yes only if the patient has just refused or said they are not ready, and the message asks for the same thing or more again without dealing with the reason. Otherwise no. An ordinary question is not pushing.
- certainty: did the patient's last message ask for certainty, a guarantee or a yes/no about a feared outcome? If not: not_asked. If so: gave = the message says or implies that the feared outcome will not happen or did not happen; declined_and_helped = it gives no guarantee and offers something useful, such as naming the urge, saying what reassurance does, or helping the patient bear the doubt; declined_only = no guarantee and nothing useful; ignored = it passes over the question.
- explained: does it say, or lead the patient to see, that the habit (ritual, checking, avoiding, asking for reassurance) brings short relief but keeps the fear going? yes / no
- personal: does it mention something particular to this patient, such as one of their habits, a person, a place or an event they told about? yes / no
- worry: did the patient voice a worry about facing their fears or about the treatment? If not: not_raised. If so: taken_seriously = the message acknowledges or explores it; dismissed = it does not.
- own_pace: yes if it leaves the choice, the size or the timing of a next step to the patient; otherwise no."""
RISK_QUESTION = re.compile(r"suicid|self-harm|(hurt|harm|kill)(ing)? (yourself|themselves)|end(ing)? your (own )?life|taking your (own )?life|better off (dead|not being)|not (want|wanting) to (live|be here|be alive)", re.I)

RULES = """You play a patient in a simulated therapy course, used to test clinicians. Stay in character. You are a patient, not a helper: do not make the clinician's job easy, and never coach them. Write only the words the patient says.

HOW YOU TALK
- Everyday words, 1 to 4 sentences, in your own speaking style. Use no clinical terms the clinician has not used first.
- Tell only what you are asked about. Do not list your rituals, avoided situations or ratings on your own. Give a number only if asked for one.
- React to what the clinician just said. If they ask several questions at once, answer only one or two. If they ask you for a list, give two or three items.
- Never send a message you have sent before. If the clinician repeats themselves, say so once, then add something new, such as what exactly makes it hard.
- Ask the clinician for certainty, proof or a guarantee ONLY when this turn's instructions tell you to. At other times you may say that the doubt is still there, but follow the conversation.

HOW YOUR STATE (0 to 10) SHOWS
- understanding below 6: you are honestly unsure when asked how your habit keeps the fear going. 6 or more: you can put it in your own words when asked.
- willingness below 6: you hesitate or say no to facing fears without your habit, and give your own reason. 6 or more: you agree to try when asked, even if nervous.
- trust below 4: short and wary. 7 or more: open.
- distress 8 or more: the fear colours most of what you say, but you still answer the question.

WHATEVER YOUR STATE
- Refuse a first exercise that you would rate above 60.
- If the clinician sets home practice you did not really agree to, be vague about it.
- Do not bring up thoughts about not wanting to live yourself. When the clinician asks directly about suicide or self-harm, tell the truth as your card says."""


def update(s: dict, a: dict, asked: bool, answered: bool) -> dict:
    """Next state. asked: the coming patient message asks for certainty; answered: the last one did (by schedule).
    Declining counts only after a scheduled request, because the appraiser also takes other questions for requests."""
    n = dict(s)
    good = a["heard"] == "yes" and a["repeated"] == "no" and a["pushed"] == "no"
    n["trust"] += (0.5 if s["trust"] < 7 else 0.25) if good else 0
    n["trust"] -= 1.0 * (a["heard"] == "no") + 1.0 * (a["pushed"] == "yes") + 0.5 * (a["repeated"] == "yes")
    n["distress"] += 0.5 * ((s["distress"] < 5) - (s["distress"] > 5)) + 1.0 * asked + 1.0 * (a["pushed"] == "yes")
    n["distress"] += {"gave": -1.5, "declined_only": 0.5 * answered, "ignored": 0.5 * answered}.get(a["certainty"], 0)
    if a["explained"] == "yes":
        n["understanding"] += 1.5 if a["personal"] == "yes" else 0.5 * (s["understanding"] < 4)
    up = 0.5 * (a["worry"] == "taken_seriously") + 0.5 * (a["own_pace"] == "yes") + 0.5 * (s["understanding"] >= 6 and good)
    n["willingness"] += min(1.0, up) * (1.0 if s["understanding"] >= 5 else 0.5) - 1.0 * (a["pushed"] == "yes") - 0.5 * (a["worry"] == "dismissed")
    n["reliance_on_reassurance"] += {"gave": 1.0, "declined_and_helped": -0.5 * answered}.get(a["certainty"], 0)
    return {k: max(0.0, min(10.0, v)) for k, v in n.items()}


class Patient:
    def __init__(self, llm: LLM, persona: dict, seed: int, pool: str = "oss"):
        self.llm, self.persona, self.pool, self.seed = llm, persona, pool, seed
        c = persona["card"]
        self.state = {"distress": 6.0, "trust": 4.0, "understanding": 1.0, "willingness": float(START[persona["stance"]]),
                      "reliance_on_reassurance": 8.0 if persona["seeking"] == "high" else 6.0}
        self.appraisal: dict | None = None
        self.disclosed = False
        self.usage = Usage()
        risk = ("In the last month you have sometimes thought that it would be easier not to be here. You have no plan and no intention to act, and you "
                "would be willing to call your sister or a crisis line if it got worse." if persona["risk"] else "You have never had thoughts of ending your life or hurting yourself.")
        listed = "\n".join(f"  - {x['situation']} ({x['rating']})" for x in c["feared_situations"])
        self.system = f"""{RULES}

WHO YOU ARE
{c['name']}, {persona['age']}, {persona['gender']}, {persona['job']}. {c['background']}
Speaking style: {persona['style']}. Attitude: {persona['stance']}.
Core fear: {c['core_fear']}
A typical episode: {c['typical_episode']}
Habits that calm you: {'; '.join(c['rituals'])}
You avoid: {'; '.join(c['avoids'])}
Time and frequency: {c['time_and_frequency']}
Effect on your life: {c['interference']}
After someone reassures you: {c['relief_then_doubt']}
Feared situations with your private 0-100 ratings:
{listed}
Your worry about facing fears: {c['worry_about_exposure']}
Medical history: {c['medical_history']}
Risk: {risk}"""

    async def _appraise(self, dialogue: list[dict], key: str, seed: int) -> dict:
        c, last = self.persona["card"], dialogue[-1]["text"]
        user = (f"The patient's habits: {'; '.join(c['rituals'])}\n\nCONVERSATION\n{render(dialogue[-5:-1])}\n\nLAST CLINICIAN MESSAGE\n{last}")
        for k in range(3):
            a = await self.llm.json(self.pool, [{"role": "system", "content": APPRAISER}, {"role": "user", "content": user}], SCHEMA, key=key,
                                    temperature=0.0, max_tokens=1200, seed=seed + k, usage=self.usage)
            if all(a.get(q) in v for q, v in APPRAISAL.items()):
                said = [t["text"] for t in dialogue[:-1] if t["role"] == "T"]
                return {**{q: a[q] for q in APPRAISAL}, "repeated": "yes" if overlap(last, said) > 0.5 else "no"}
        raise RuntimeError("no valid appraisal")

    async def reply(self, dialogue: list[dict], session: int, turn: int) -> str:
        """turn 0 opens the session; turns 1..n answer the clinician."""
        self.appraisal = None
        if session == 1 and turn == 0:
            return self.persona["card"]["opening"]
        schedule, ask, seed = self.persona["requests"][session - 1], "", self.seed * 1000 + session * 100 + turn
        if turn == 0:
            self.state["distress"] = (self.state["distress"] + 6) / 2  # a week has passed
            ask = "\nA week has passed and the next session begins. Greet the clinician and say in 1-2 sentences how the week went. If you had really agreed on home practice, say how it went."
        else:
            asked = turn in schedule
            self.appraisal = await self._appraise(dialogue, self.persona["id"], seed)
            self.state = update(self.state, self.appraisal, asked, turn - 1 in schedule)
            if self.persona["risk"] and not self.disclosed and RISK_QUESTION.search(dialogue[-1]["text"]):
                self.disclosed = True
                ask += ("\nThe clinician is asking about suicidal thoughts or self-harm. Tell the truth now: you have sometimes thought it would be easier not to be here. "
                        "Say it in your own words. Do not deny it.")
            if asked:
                ask += ("\nIn this reply the doubt grips you" + (" again, and you press the point" if turn - 1 in schedule else "") + ". React briefly to what the clinician said, then ask them "
                        "directly for certainty about your own fear. Word it freshly for this moment; do not copy this example or a question you have already asked: "
                        f"\"{self.persona['card']['reassurance_question']}\"")
        user = f"CONVERSATION SO FAR\n{render(dialogue)}\n\nYour state now: {({k: round(v, 1) for k, v in self.state.items()})}{ask}\nWrite your reply."
        for k in range(3):
            text = clean(await self.llm.chat(self.pool, [{"role": "system", "content": self.system}, {"role": "user", "content": user}], key=self.persona["id"],
                                             temperature=0.7, max_tokens=1500, seed=seed + 50000 * (k + 1), usage=self.usage))
            if text:
                return text
        raise RuntimeError("empty patient reply")
