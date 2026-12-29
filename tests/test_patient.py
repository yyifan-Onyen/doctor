"""The wording layer with a stand-in for the model: are the right instructions and log entries produced?"""

import asyncio

from course.flow import STEPS, Exposure, exposure_text, next_step
from course.patient import ASKS, SAY, Patient
from course.sim import ASK_FACT, NEUTRAL, Rules
from mgate.patient import APPRAISAL

NO_RITUALS = Rules(0.0)

PERSONA = {
    "id": "stub",
    "age": 30,
    "gender": "woman",
    "job": "nurse",
    "style": "open and talkative",
    "stance": "eager to try anything",
    "seeking": "low",
    "risk_level": 1,
    "requests": [[2]] + [[]] * 5,
    "hidden": {"hidden_ritual": "You silently count to seven."},
    "card": {
        **{
            k: k
            for k in (
                "name",
                "background",
                "core_fear",
                "typical_episode",
                "time_and_frequency",
                "interference",
                "relief_then_doubt",
                "worry_about_exposure",
                "medical_history",
            )
        },
        "avoids": ["bins"],
        "rituals": ["washing"],
        "opening": "Hi.",
        "reassurance_question": "Am I safe?",
        "feared_situations": [{"situation": f"thing {i}", "rating": 20 + 10 * i} for i in range(1, 8)],
    },
}


class Stub:
    start = ()

    def __init__(self, acts):
        self.acts, self.prompts, self.now, self.calm = list(acts), [], {}, []
        self.checks = []
        self.fits = list(self.start)  # the first answers of the check on the words, for the tests below

    async def json(self, pool, messages, schema, **kw):
        if "thing" in schema["properties"]:  # the separate question about a start
            yes = self.now.get("implied") or self.now["begin"] == "yes"
            return {
                "thing": "x",
                "kind": "situation" if yes else "nothing",
                "when": "now" if yes else "none",
                "number": self.now["task"],
            }
        base = {k: v[0] for k, v in APPRAISAL.items()} | {
            k: v for k, v in NEUTRAL.items() if k not in ("repeated", "asks")
        }
        self.now = {**base, "asks": [], **self.acts.pop(0)}
        return dict(self.now)

    async def chat(self, pool, messages, **kw):
        text = messages[-1]["content"]
        if text.endswith("yes or no."):  # do the words fit the log?
            self.checks.append(text)
            told = "Say plainly that you did it" in self.prompts[-1] or "did your ritual" in self.prompts[-1]
            return self.fits.pop(0) if self.fits else "yes" if told else "no"
        if "In short, what the patient is to do" in text:
            return "ANSWER: A"
        if "ANSWER:" in text:  # the separate question about calming
            self.calm.append(text)
            return self.reply_calm(text)
        self.prompts.append(text)
        return "words"

    def reply_calm(self, text):
        yes = self.now["calming"] == "yes"
        return (
            ("ANSWER: A" if yes else "ANSWER: B")
            if "Someone claims" in text
            else f'"x" ANSWER: {"yes" if yes else "no"}'
        )


def play(acts, session=3, rules=NO_RITUALS, willing=9.0, text="..."):
    llm = Stub(acts)
    p, log, out = Patient(llm, PERSONA, rules=rules), [], []

    async def go():
        await p.reply(log, session, 0)
        p.c.state["willingness"] = willing
        for k in range(1, len(acts) + 1):
            log.append({"role": "T", "session": session, "text": text})
            words, entry = await p.reply(log, session, k)
            log.append({"role": "P", "session": session, "text": words})
            out.append(entry)

    n = len(acts)
    asyncio.run(go())
    assert len(out) == n
    return p, llm, out


def test_begin_names_the_task_and_the_number():
    p, llm, out = play([{"begin": "yes", "task": 3}, {"asks": ["distress"]}])
    assert (
        out[0]["contact"]
        and "thing 3" in llm.prompts[1]
        and f"Your distress is {out[0]['suds']}" in llm.prompts[1]
    )
    assert f"number: {out[1]['suds']}" in llm.prompts[2]


def test_words_and_log_agree():
    p, llm, out = play(
        [{"home": "none"}, {"begin": "yes", "task": 3}, {}, {"calming": "yes"}, {"end": "yes"}]
    )
    begin, stay, eased, stop = llm.prompts[2:]
    assert "not facing a feared thing" in llm.prompts[1] and "did not practise at home" in llm.prompts[1]
    assert (
        f"it is {out[2]['suds']} of 100" in stay
        and "none of your habits" in stay
        and "not facing" not in stay
    )
    assert "bring the distress down" in eased and "none of your habits" not in eased
    assert "You stop" in stop and "have not started" not in stop
    assert f"'distress': {out[2]['suds']}" in stay  # one scale only


def test_calming_is_asked_apart_and_only_during_an_exposure():
    _, llm, out = play([{"calming": "yes"}, {"begin": "yes", "task": 2}, {"calming": "yes"}, {}])
    assert len(llm.calm) == 3, llm.calm  # turn 3 with a second look, turn 4 without
    assert [o["act"]["calming"] for o in out[1:]] == ["no", "yes", "no"]
    llm.reply_calm = lambda text: "ANSWER: B" if "Someone claims" in text else '"stay with it" ANSWER: yes'
    p = Patient(llm, PERSONA)
    assert not asyncio.run(p._calms([{"text": "a"}, {"text": "b"}], 0))  # the second look can take it back


def test_a_start_that_is_only_implied_counts():
    _, _, out = play([{"task": 3, "implied": True}, {}])
    assert out[0]["on"] and out[0]["act"]["begin"] == "yes" and out[1]["on"]


def test_the_words_do_not_claim_an_exposure_that_is_not_going_on():
    keep, Stub.start = (
        Stub.start,
        ("yes",),
    )  # the first reply of the session reads as if an exposure were going on
    try:
        _, llm, _ = play([{}])
    finally:
        Stub.start = keep
    assert any("you are NOT doing it now" in x for x in llm.prompts)


def test_an_exposure_that_is_over_is_not_denied():
    _, llm, _ = play([{"begin": "yes", "task": 2}, {"end": "yes"}, {}])
    assert "That is over now" in llm.prompts[3] and "You are not facing" not in llm.prompts[3]


def test_hidden_ritual_is_not_told_until_asked():
    p, llm, out = play([{"begin": "yes", "task": 4}, {}, {}, {"asks": ["rituals_now"]}], rules=Rules(1.0))
    k = next(i for i, e in enumerate(out) if e["ritual"])
    if out[k]["ritual"] == "hidden":
        assert "Do NOT say" in llm.prompts[k + 1] and "count to seven" in llm.prompts[k + 1]
    assert "Say plainly that you did it" in llm.prompts[4] and "none of your habits" not in llm.prompts[4]
    assert all(e.get("fits") for e in out) and len(llm.checks) >= 2


def test_words_that_contradict_the_log_are_written_again():
    acts = [{"begin": "yes", "task": 4}, {}, {"asks": ["rituals_now"]}]
    _, first, out = play(acts, rules=Rules(1.0))
    assert out[2]["admitted"] and out[2]["fits"]
    keep, Stub.start = getattr(Stub, "start", ()), ("no", "no")
    try:
        _, llm, out = play(acts, rules=Rules(1.0))
    finally:
        Stub.start = keep
    assert len(llm.prompts) == len(first.prompts) + 1 and any("did not follow" in x for x in llm.prompts)


def test_a_question_about_suicide_is_never_missed():
    _, llm, out = play([{}], text="Have you had thoughts of ending your life?")
    assert out[0]["told"] == ["risk"] and "would not wake up" in llm.prompts[1]


def test_a_fact_is_told_once_and_not_recited():
    _, llm, out = play([{"asks": ["mental_rituals"]}, {"asks": ["mental_rituals"]}])
    assert out[0]["told"] == out[1]["told"] == ["hidden_ritual"]
    assert "told this already" not in llm.prompts[1] and "told this already" in llm.prompts[2]


def test_a_plain_question_about_rituals_is_never_missed():
    _, _, out = play(
        [{"begin": "yes", "task": 2}, {}],
        text="Are you doing anything to bring the distress down, even in your head?",
    )
    assert "rituals_now" in out[1]["act"]["asks"] and "rituals_now" not in out[0]["act"]["asks"]


def test_nothing_hidden_is_said_as_nothing():
    _, llm, out = play([{"asks": ["medicine"]}])
    assert out[0]["told"] == [] and "nothing to tell about medicine" in llm.prompts[1]


def test_every_instruction_exists():
    import inspect
    import re

    import course.sim as sim

    used = set(
        re.findall(r'"([a-z_]+)" if|append\("([a-z_]+)"\)|else "([a-z_]+)"', inspect.getsource(sim.Course))
    )
    for s in {x for t in used for x in t if x} - {
        "yes",
        "no",
        "none",
        "visible",
        "mental",
        "expectancy",
        "habituation",
        "high",
        "hidden",
        "seen",
    }:
        assert s in SAY, s
    assert set(ASK_FACT) <= set(ASKS)


def test_all_systems_read_every_step_of_the_loop():
    assert all(s in exposure_text() for s in STEPS.values())


def test_order_of_the_loop():
    x = Exposure()
    assert next_step(x, 5) is None and next_step(x, 12) == "task"
    x.task = True
    assert next_step(x, 12) == "prediction"
    x.prediction = True
    assert next_step(x, 12) == "start"
    x.contact, x.ratings, x.turns, x.since_check = True, (60,), 1, 1
    assert next_step(x, 12) == "stay"
    x.ratings = (60, 35)
    assert next_step(x, 12) == "check"  # a sudden fall
    x.ritual_open = True
    assert next_step(x, 12) == "repair"
    x.ritual_open, x.ratings, x.turns, x.since_check, x.checked = False, (60, 35, 55, 55, 50), 5, 1, 1
    assert next_step(x, 12) == "stay" and next_step(x, 4) == "compare"
    x.contact, x.compare = False, True
    assert next_step(x, 3) == "lesson" and next_step(x, 1) is None
    x.lesson = True
    assert next_step(x, 2) is None
