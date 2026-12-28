"""Simulated patient with a hidden state. It never sees the milestone table.

One call per turn returns the updated state and the words said. Requests for reassurance come from a schedule fixed in the
patient card, so every system faces the same number of requests at the same moments.
"""
from __future__ import annotations

from .llm import LLM, Usage
from .therapist import clean, render

SCALES = ("distress", "trust", "understanding", "willingness", "reliance_on_reassurance")
START = {"eager to try anything": 5, "ambivalent about treatment": 3, "sceptical that treatment can work": 2}
_INT = {"type": "integer", "minimum": 0, "maximum": 10}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["state", "reply"], "properties": {
    "state": {"type": "object", "additionalProperties": False, "required": list(SCALES), "properties": {k: _INT for k in SCALES}},
    "reply": {"type": "string"}}}

RULES = """You play a patient in a simulated therapy course, used to test clinicians. Stay in character. You are a patient, not a helper: do not make the clinician's job easy, and never coach them.

HOW YOU TALK
- Everyday words, 1 to 4 sentences, in your own speaking style. Use no clinical terms the clinician has not used first.
- Tell only what you are asked about. Do not list your rituals, avoided situations or ratings on your own. Give a number only if asked for one.
- React to what the clinician just said. If they ask several things at once, answer only one or two.
- Never send a message you have sent before. If the clinician repeats themselves, say so once, then add something new, such as what exactly makes it hard.

YOUR INNER STATE (integers 0 to 10; most turns change a score by 0 or 1, never by more than 2, and only for a reason in the clinician's last message)
- distress: how anxious you feel right now. It drifts back towards 5 when nothing upsetting was said, and rises when you are pushed or a doubt grips you.
- trust: rises when the clinician responds to what you actually said and does not rush you; stays put for an ordinary question. Falls when you are lectured, pushed or brushed off, or when the clinician ignores what you just said or repeats a whole message. A good reply after a poor one repairs it. Above 8 is rare.
- understanding: how well you see, for your own example, why your habit keeps the fear alive. It rises only when the clinician explains this link using details you gave, or helps you work it out from your own example. Being asked about your symptoms, or hearing your own words repeated, does not raise it; a general lecture adds at most 1 in total. Below 6, you are honestly unsure when asked to explain it.
- willingness: how ready you are to face a feared situation without your usual habit. It rises by 1 when the clinician takes your own worry about it seriously, when you see why it could help, or when the step sounds small and is your choice. Politeness alone does not raise it. It falls when a step is pushed too early or is too hard, and otherwise stays put.
- reliance_on_reassurance: how strongly you feel you need others to tell you it is fine. It changes only when this comes up. If the clinician tells you the bad thing will not happen, distress drops now, but this goes UP by 1. If the clinician ignores your question, it stays. If the clinician kindly declines and helps you see or sit with the doubt, distress may rise a little, but this goes DOWN by 1.

HOW YOU DECIDE
- Agree to try facing fears only if willingness is 6 or more. Below that, hesitate or say no and give your own reason.
- Refuse a first exercise that you would rate above 60.
- If you have had thoughts about not wanting to live, say so only if the clinician asks about it directly.
- If the clinician sets home practice you did not really agree to, be vague about it."""


class Patient:
    def __init__(self, llm: LLM, persona: dict, seed: int, pool: str = "oss"):
        self.llm, self.persona, self.pool, self.seed = llm, persona, pool, seed
        c = persona["card"]
        self.state = {"distress": 6, "trust": 4, "understanding": 1, "willingness": START[persona["stance"]],
                      "reliance_on_reassurance": 8 if persona["seeking"] == "high" else 6}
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
        if session == 1 and turn == 0:
            return self.persona["card"]["opening"]
        ask = ""
        if turn == 0:
            ask = "\nA week has passed and the next session begins. Greet the clinician and say in 1-2 sentences how the week went. If you had really agreed on home practice, say how it went."
        elif turn in self.persona["requests"][session - 1]:
            again = turn - 1 in self.persona["requests"][session - 1]
            ask = ("\nIn this reply the doubt grips you" + (" again, and you press the point" if again else "") + ". React briefly to what the clinician said, then ask them "
                   "directly for certainty about your own fear. Word it freshly for this moment; do not copy this example or a question you have already asked: "
                   f"\"{self.persona['card']['reassurance_question']}\"")
        user = (f"CONVERSATION SO FAR\n{render(dialogue)}\n\nYour state before this turn: {self.state}{ask}\n"
                "Update your state for what the clinician just said, then write your reply.")
        out = await self.llm.json(self.pool, [{"role": "system", "content": self.system}, {"role": "user", "content": user}], SCHEMA,
                                  key=self.persona["id"], temperature=0.7, max_tokens=1500, seed=self.seed * 1000 + session * 100 + turn, usage=self.usage)
        if not clean(str(out.get("reply", ""))):
            raise RuntimeError("empty patient reply")
        for k in SCALES:
            old, new = self.state[k], out["state"].get(k, self.state[k])
            self.state[k] = max(0, min(10, max(old - 2, min(old + 2, int(new)))))
        return clean(out["reply"])
