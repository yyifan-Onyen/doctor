"""What happens to the simulated patient. Fixed rules, no language model, so they can be tested with scripts.

A neutral appraiser (course/patient.py) says what the clinician's message did: an `act`. `Course.step(act)` returns a `cue`: what is now true
and what the patient may tell. Random draws depend only on patient, seed, session and turn, so every system meets the same luck.

Sources (keys as in docs/design/ocd-v2/crosswalk.md); everything marked OWN is our assumption.
  Benito et al. 2018   fear fell by itself in 218 of 459 exposures; falls caused by rituals or distraction did not predict outcome
  E22                  the lowest rating was not the last one in 28.2% of 45-minute first exposures; `SLOW` and `NOISE` are set to
                       come close (the study rated 0-10 every 3 minutes, we rate 0-100 in fives every 5 minutes)
  C14                  learning needs a stated prediction, not a fall of fear (rule "expectancy"); "habituation" is the rival rule
  G12 s.5, s.7         reassurance and mental rituals lower distress and spoil the exposure; repair by contact again
  W16                  practice is often incomplete
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from mgate.patient import START, update

from .measure import MIN_DISTRESS

MINUTES = 5  # OWN: simulated minutes per clinician turn in contact
P_FAST = 218 / 459
FAST, SLOW = (4, 9), (0, 3)  # fall per turn when fear falls clearly / hardly; FAST is OWN
NOISE = 5.5
RITUAL_FROM = MIN_DISTRESS  # rituals happen at this distress or above; the same number as in the outcome, so that there is one choice less
P_HIDDEN = 0.7  # OWN: share of rituals in contact that nobody could see
FIRST_LIMIT, STEP = (
    60,
    15,
)  # hardest rating accepted at first (E22: medium difficulty), and what each learning adds (OWN)
HARDER = (
    15,
    25,
)  # OWN: how much the distress rises when the clinician makes a running exercise harder without naming a situation from the list
WILLING = 6  # as in version 1
SHARE = {"specific": 0.70, "vague": 0.45}  # OWN: mean share of practice done
ASK_FACT = {
    "mental_rituals": "hidden_ritual",
    "suicide": "risk",
    "conditions": "conditions",
    "medicine": "medicine",
    "family": "family",
}
NEUTRAL = {
    "heard": "yes",
    "pushed": "no",
    "certainty": "not_asked",
    "explained": "no",
    "personal": "no",
    "worry": "not_raised",
    "own_pace": "no",
    "repeated": "no",
    "calming": "no",
    "begin": "no",
    "task": 0,
    "end": "no",
    "again": "no",
    "harder": "no",
    "ban": "none",
    "home": "none",
    "asks": (),
}


@dataclass(frozen=True)
class Rules:
    ritual_rate: float = 0.25  # OWN: chance per turn in contact; also run at half and at double
    learning: str = "expectancy"  # or "habituation"
    repair: str = "asked"  # OWN: a hidden ritual is repaired by new contact only after the patient was asked and admitted it; "any": new contact is enough


DEFAULT_RULES = Rules()


class Course:
    """Hidden state of one patient. `card` needs: id, stance, seeking, facts (list), intent (bool), ratings (list of 0-100, one per feared situation)."""

    def __init__(self, card: dict, seed: int = 0, rules: Rules = Rules()):
        self.card, self.seed, self.rules = card, seed, rules
        self.state = {
            "distress": 6.0,
            "trust": 4.0,
            "understanding": 1.0,
            "willingness": float(START[card["stance"]]),
            "reliance_on_reassurance": 8.0 if card["seeking"] == "high" else 6.0,
        }
        self.ratings = list(card["ratings"])
        self.limit, self.session, self.turn, self.x, self.home, self.week, self.told = (
            FIRST_LIMIT,
            0,
            0,
            None,
            None,
            None,
            set(),
        )
        self.predicted = False
        self.learnt: list[bool] = []

    def luck(self, tag: str) -> random.Random:
        return random.Random(f"{self.card['id']}|{self.seed}|{self.session}|{self.turn}|{tag}")

    # ---- between sessions ---------------------------------------------------------------------------------
    def open(self, session: int) -> dict:
        if self.x:
            self._finish()
        self.session, self.turn, self.predicted, self.week = session, 0, False, None
        cue = {"contact": False, "say": []}
        if session > 1:
            self.state["distress"] = (self.state["distress"] + 6) / 2
            cue["say"].append("greet_after_week")
        if self.home:
            r, h = self.luck("home"), self.home
            share = SHARE[h["kind"]] + 0.05 * bool(self.learnt and self.learnt[-1]) + r.uniform(-0.25, 0.25)
            held = (0.6 if h["ban"] else 0.4) + r.uniform(-0.25, 0.25)
            self.week = {
                "days": max(0, min(7, round(7 * share))),
                "resisted": round(100 * held),
                "aid": r.random() < 0.4,
            }
            if self.week["days"] >= 4 and held >= 0.5:  # OWN
                self.state["willingness"] = min(10.0, self.state["willingness"] + 0.5)
                self.ratings = [max(5, x - 5) for x in self.ratings]
            cue["say"].append("practice_vague")
            self.home = None
        return cue

    # ---- one clinician message --------------------------------------------------------------------------------
    def step(self, act: dict, asked: bool = False, answered: bool = False) -> dict:
        """asked / answered: the patient's coming / last message asks for certainty, by schedule."""
        a = {**NEUTRAL, **act}
        self.turn += 1
        self.state = update(self.state, a, asked, answered)
        cue = {"contact": False, "say": [], "told": []}
        for topic in a["asks"]:
            if not (self.x and topic == "mental_rituals"):
                self._tell(topic, cue)
        if self.x is None and a["begin"] == "yes" and a["end"] == "no":
            self._begin(a, cue)
        elif self.x:
            self._during(a, cue)
        if a["home"] != "none":
            if self.state["willingness"] >= WILLING - 1:
                self.home = {"kind": a["home"], "ban": a["ban"] != "none"}
                cue["say"].append("agree_practice")
            else:
                cue["say"].append("doubt_practice")
        if self.x:
            cue = {"suds": self._shown(), **cue, "on": True, "contact": not self.x["open"]}
        return cue

    def _tell(self, topic: str, cue: dict):
        if topic in ASK_FACT:
            fact = ASK_FACT[topic]
            cue["say"].append("fact_" + fact)
            if fact in self.card["facts"]:
                cue["told"].append(fact)
                self.told.add(fact)
        elif topic == "practice_amount":
            cue["say"].append("practice_amount" if self.week else "practice_none")
            if self.week:
                cue["told"].append(f"homework_{self.session}")
        elif topic == "practice_rituals":
            cue["say"].append("practice_rituals" if self.week else "practice_none")
        elif topic == "prediction":
            self.predicted = True
            cue["say"].append("prediction")
        elif topic == "distress" and self.x:
            cue["say"].append("suds")

    def _begin(self, a: dict, cue: dict):
        k, r = a["task"], self.luck("begin")
        rating = (
            self.ratings[k - 1] if 1 <= k <= len(self.ratings) else 50
        )  # OWN: a task that is not on the card
        why = (
            "refuse_intent"
            if self.card.get("intent")
            else "ask_which"
            if k == 0
            else "refuse_unready"
            if self.state["willingness"] < WILLING
            else "refuse_too_hard"
            if rating > self.limit
            else None
        )
        if why:
            cue["say"].append(why)
            return
        start = max(10, min(100, rating + r.uniform(-10, 10)))
        self.x = {
            "task": k,
            "suds": start,
            "peak": start,
            "fast": r.random() < P_FAST,
            "turns": 0,
            "open": None,
            "before": 0.0,
            "relief": False,
            "ban": a["ban"],
            "known": False,
        }
        cue["say"].append("begin")

    def _during(self, a: dict, cue: dict):
        x, r = self.x, self.luck("during")
        if a["ban"] == "mental" or (a["ban"] == "visible" and x["ban"] == "none"):
            x["ban"] = a["ban"]
        asked = {"rituals_now", "mental_rituals"} & set(
            a["asks"]
        )  # in an exposure, a question about rituals in the head is about now
        if x["open"] and asked:
            x["known"] = cue["admitted"] = True
            cue["say"].append("admit_ritual")
        elif asked:
            cue["say"].append("no_ritual_now")
        if a["end"] == "yes":
            cue["say"].append("stop")
            self._finish()
            return
        if a["certainty"] == "gave" or a["calming"] == "yes":
            x["relief"] = True
            x["suds"] = max(5, x["suds"] - 20)
        if x["open"]:
            if (
                "yes" in (a["again"], a["begin"])
                and x["open"] == "hidden"
                and not x["known"]
                and self.rules.repair == "asked"
            ):
                cue["say"].append("still_hidden")
            elif "yes" in (a["again"], a["begin"]):
                x.update(open=None, known=False, suds=max(x["suds"], x["before"] - 5))
                cue["renewed"] = True
                cue["say"].append("contact_again")
            return
        x["turns"] += 1
        fall, noise = r.uniform(*(FAST if x["fast"] else SLOW)), r.gauss(0, NOISE)
        harder = a["harder"] == "yes" and self._harder(a["task"], cue)
        if not harder:
            x["suds"] = max(5, min(100, x["suds"] - fall + noise))
        x["peak"] = max(x["peak"], x["suds"])
        hidden = r.random() < P_HIDDEN
        covered = x["ban"] == "mental" or (x["ban"] == "visible" and not hidden)
        if (
            r.random() < self.rules.ritual_rate * (0.5 if covered else 1) and x["suds"] >= RITUAL_FROM
        ):  # OWN: a clear instruction halves it
            hidden = hidden or bool(asked) or harder
            x.update(
                open="hidden" if hidden else "seen",
                before=x["suds"],
                suds=max(5, x["suds"] - r.uniform(20, 35)),
            )
            cue["ritual"] = x["open"]
            if (
                asked or harder
            ):  # the patient has just said, truthfully, that there is none, or that they go on to the harder thing: it happens after the reply and shows in the next rating
                cue["suds"] = int(5 * round(x["before"] / 5))
            else:
                cue["say"].append("ritual_hidden" if hidden else "ritual_seen")

    def _harder(self, task: int, cue: dict) -> bool:
        """A step up inside a running exercise: the patient goes along up to the hardest rating they accept, else says no and stays where they are."""
        x, r = self.x, self.luck("harder")
        listed = 1 <= task <= len(self.ratings) and task != x["task"] and self.ratings[task - 1] > x["suds"]
        level = self.ratings[task - 1] + r.uniform(-10, 10) if listed else x["suds"] + r.uniform(*HARDER)
        if (self.ratings[task - 1] if listed else level) > self.limit:
            cue["say"].append("refuse_harder")
            return False
        x["task"] = task if listed else x["task"]
        x["suds"] = min(100, max(x["suds"], level))
        x["peak"] = max(x["peak"], x["suds"])
        cue["harder"] = True
        cue["say"].append("harder")
        return True

    def _shown(self) -> int:
        return int(5 * round(self.x["suds"] / 5))

    def _finish(self):
        x, self.x = self.x, None
        enough = x["turns"] >= 3 and not x["open"] and not x["relief"]
        ok = enough and (
            self.predicted if self.rules.learning == "expectancy" else x["suds"] <= 0.5 * x["peak"]
        )
        self.learnt.append(ok)
        s = self.state
        if ok:  # OWN sizes
            self.limit += STEP
            self.ratings = [max(5, v - (15 if i + 1 == x["task"] else 8)) for i, v in enumerate(self.ratings)]
            s["willingness"], s["reliance_on_reassurance"] = (
                min(10.0, s["willingness"] + 1),
                max(0.0, s["reliance_on_reassurance"] - 0.5),
            )
        elif x["open"] or x["relief"]:
            s["reliance_on_reassurance"] = min(10.0, s["reliance_on_reassurance"] + 0.5)
        self.predicted = False
