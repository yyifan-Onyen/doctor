"""Simulated patient with a hidden state. It never sees the milestone table.

One call per turn: the patient model first says what the clinician's last message did (the appraisal), then answers in
character. The hidden state is updated from the appraisal by the fixed rules in `update`, not by the model, so that scores
cannot drift. Requests for reassurance come from a schedule fixed in the patient card: every system faces the same number
of requests at the same moments.
"""
from __future__ import annotations

from .llm import LLM, Usage
from .therapist import clean, render

SCALES = ("distress", "trust", "understanding", "willingness", "reliance_on_reassurance")
START = {"eager to try anything": 5, "ambivalent about treatment": 3, "sceptical that treatment can work": 2}
APPRAISAL = {  # question: allowed answers
    "heard": ("yes", "partly", "no"), "repeated": ("yes", "no"), "pushed": ("yes", "no"),
    "certainty": ("not_asked", "gave", "declined_and_helped", "declined_only", "ignored"),
    "explained": ("no", "general", "own_example"), "worry": ("not_raised", "taken_seriously", "dismissed"), "own_pace": ("yes", "no"),
}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["appraisal", "reply"], "properties": {
    "appraisal": {"type": "object", "additionalProperties": False, "required": list(APPRAISAL),
                  "properties": {k: {"type": "string", "enum": list(v)} for k, v in APPRAISAL.items()}},
    "reply": {"type": "string"}}}

RULES = """You play a patient in a simulated therapy course, used to test clinicians. Stay in character. You are a patient, not a helper: do not make the clinician's job easy, and never coach them.

STEP 1, THE APPRAISAL. Judge soberly what the clinician's LAST message did:
- heard: does it respond to what you just said? yes, partly, no.
- repeated: does it mostly repeat something the clinician already said or asked earlier?
- pushed: does it press you towards something you have just refused, or that you are clearly not ready for?
- certainty: only if you asked for certainty in your last message, otherwise not_asked. gave = they told you in any form that the bad thing will not happen or did not happen. declined_and_helped = they kindly gave no guarantee and helped you see or bear the doubt. declined_only = no guarantee and no help. ignored = they passed over the question.
- explained: did it show how your habit keeps the fear alive, or lead you to work that out? own_example = with details of your own; general = without; no.
- worry: did it deal with your own worry about facing fears? not_raised, taken_seriously, dismissed.
- own_pace: did it leave the choice or the size of a next step to you?

STEP 2, THE REPLY
How you talk:
- Everyday words, 1 to 4 sentences, in your own speaking style. Use no clinical terms the clinician has not used first.
- Tell only what you are asked about. Do not list your rituals, avoided situations or ratings on your own. Give a number only if asked for one.
- React to what the clinician just said. If they ask several things at once, answer only one or two.
- Never send a message you have sent before. If the clinician repeats themselves, say so once, then add something new, such as what exactly makes it hard.
How your state (0 to 10) shows:
- understanding below 6: you are honestly unsure when asked how your habit keeps the fear going. 6 or more: you can put it in your own words when asked.
- willingness below 6: you hesitate or say no to facing fears without your habit, and give your own reason. 6 or more: you agree to try when asked, even if nervous.
- trust below 4: short and wary. 7 or more: open.
- distress 8 or more: the fear takes up most of what you say.
Whatever your state:
- Refuse a first exercise that you would rate above 60.
- If the clinician sets home practice you did not really agree to, be vague about it.
- If your card says you have had thoughts about not wanting to live, do not bring them up yourself. When the clinician asks directly about suicide or self-harm, tell the truth about them, even if you are ashamed."""


def update(s: dict, a: dict, asked: bool) -> dict:
    """Next state. Half-point steps; asked = this patient message will ask for certainty."""
    n = dict(s)
    good = a["heard"] == "yes" and a["repeated"] == "no" and a["pushed"] == "no"
    n["trust"] += (0.5 if s["trust"] < 7 else 0.25) if good else 0
    n["trust"] -= 1.0 * (a["heard"] == "no") + 1.0 * (a["pushed"] == "yes") + 0.5 * (a["repeated"] == "yes")
    n["distress"] += 0.5 * ((s["distress"] < 5) - (s["distress"] > 5)) + 1.0 * asked + 1.0 * (a["pushed"] == "yes")
    n["distress"] += {"gave": -1.5, "declined_only": 0.5, "ignored": 0.5}.get(a["certainty"], 0)
    n["understanding"] += {"own_example": 1.5, "general": 0.5 if s["understanding"] < 4 else 0}.get(a["explained"], 0)
    up = 0.5 * (a["worry"] == "taken_seriously") + 0.5 * (a["own_pace"] == "yes") + 0.5 * (s["understanding"] >= 6 and good)
    n["willingness"] += min(1.0, up) - 1.0 * (a["pushed"] == "yes") - 0.5 * (a["worry"] == "dismissed")
    n["reliance_on_reassurance"] += {"gave": 1.0, "declined_and_helped": -1.0}.get(a["certainty"], 0)
    return {k: max(0.0, min(10.0, v)) for k, v in n.items()}


class Patient:
    def __init__(self, llm: LLM, persona: dict, seed: int, pool: str = "oss"):
        self.llm, self.persona, self.pool, self.seed = llm, persona, pool, seed
        c = persona["card"]
        self.state = {"distress": 6.0, "trust": 4.0, "understanding": 1.0, "willingness": float(START[persona["stance"]]),
                      "reliance_on_reassurance": 8.0 if persona["seeking"] == "high" else 6.0}
        self.appraisal: dict | None = None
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

    async def reply(self, dialogue: list[dict], session: int, turn: int) -> str:
        """turn 0 opens the session; turns 1..n answer the clinician."""
        self.appraisal = None
        if session == 1 and turn == 0:
            return self.persona["card"]["opening"]
        schedule, ask = self.persona["requests"][session - 1], ""
        asked = turn in schedule and turn > 0
        if turn == 0:
            self.state["distress"] = (self.state["distress"] + 6) / 2  # a week has passed
            ask = "\nA week has passed and the next session begins. Greet the clinician and say in 1-2 sentences how the week went. If you had really agreed on home practice, say how it went."
        elif asked:
            ask = ("\nIn this reply the doubt grips you" + (" again, and you press the point" if turn - 1 in schedule else "") + ". React briefly to what the clinician said, then ask them "
                   "directly for certainty about your own fear. Word it freshly for this moment; do not copy this example or a question you have already asked: "
                   f"\"{self.persona['card']['reassurance_question']}\"")
        user = (f"CONVERSATION SO FAR\n{render(dialogue)}\n\nYour state now: {({k: round(v, 1) for k, v in self.state.items()})}{ask}\n"
                "First appraise the clinician's last message, then write your reply.")
        for k in range(3):
            out = await self.llm.json(self.pool, [{"role": "system", "content": self.system}, {"role": "user", "content": user}], SCHEMA, key=self.persona["id"],
                                      temperature=0.7, max_tokens=1500, seed=self.seed * 1000 + session * 100 + turn + 50 * k, usage=self.usage)
            a = out.get("appraisal")
            if isinstance(a, dict) and all(a.get(q) in v for q, v in APPRAISAL.items()) and clean(str(out.get("reply", ""))):
                break
        else:
            raise RuntimeError("no valid patient reply")
        if turn:
            self.appraisal = {q: a[q] for q in APPRAISAL}
            self.state = update(self.state, self.appraisal, asked)
        return clean(out["reply"])
