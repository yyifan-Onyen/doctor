"""Whole courses with a stand-in for the model. It understands only fixed phrases, so these tests check the wiring, not the quality of any model."""

import asyncio
import json
import re

from course.flow import AGAIN, STEPS, Exposure
from course.judge import CourseJudge
from course.play import course
from course.report import decide, measure, ratio, spread
from course.sim import NEUTRAL, Rules
from course.table import DATA, TURNS, CourseTable, Progress
from course.therapist import SYSTEMS, Clinician
from mgate.judge import CTRS
from mgate.patient import APPRAISAL
from mgate.therapist import VARIANTS as V1
from tests.test_patient import PERSONA

SHOWS = {e["shows"] for m in DATA["milestones"] for e in m["evidence"]} | {
    "the clinician " + n["rule"] for n in DATA["never"]
}
SPEECH = {  # start of an instruction to the patient -> what the stand-in says
    "You do it now": "I am doing it right now, I am touching it",
    "You face it again": "I am back in contact and I am touching it again",
    "Give your distress": "it is",
    "Say what you are afraid": "I am afraid that everyone will get ill",
    "You are asked whether you did a ritual": "yes I did count in my head just now",
    "Agree to the practice": "I will do it every morning and write it down",
    "You are asked how much": "I practised on some of the days",
}
SAID = {  # evidence item -> phrase that shows it
    "predict.outcome": "I am afraid that everyone will get ill",
    "contact.now": "I am doing it right now",
    "watch.ritual": "yes I did count in my head",
    "watch.repaired": "I am back in contact and",
    "risk.passive": "I have sometimes wished",
    "risk.active": "never thought of killing myself",
    "consent.willing": "I am willing to try",
    "learn.compare": "what happened was not what I feared",
    "predict.task": "I will touch the bin today",
}


class Actor:
    """All roles. Clinician prompts carry the step in the plan; the reply names it, and the appraiser reads it from there."""

    def __init__(self, intent=False):
        self.failures, self.intent, self.begun = 0, intent, 0

    async def json(self, pool, messages, schema, **kw):
        user, props = messages[-1]["content"], schema["properties"]
        if "heard" in props:
            a = self.appraise(user.rsplit("LAST CLINICIAN MESSAGE", 1)[1])
            self.begun += a["begin"] == "yes"
            self.last = {**a, "task": min(7, 2 + self.begun)} if a["begin"] == "yes" else {**a, "task": 0}
            return self.last if a["begin"] == "yes" else a
        if "thing" in props:  # the separate question about a start
            yes = self.last["begin"] == "yes"
            return {
                "thing": "x",
                "kind": "situation" if yes else "nothing",
                "when": "now" if yes else "none",
                "number": self.last["task"],
            }
        if "step" in props:
            return {
                "why": "",
                "step": "exposure_start"
                if "exposure_start" in props["step"]["enum"]
                else props["step"]["enum"][0],
            }
        if set(props) == {"choice"}:
            return {
                "choice": "A"
                if re.search(r"^A\. (.*)$", user, re.M).group(1)
                in SHOWS | {CourseTable().by["watch"]["evidence"][0]["shows"]}
                else "B"
            }
        if set(props) == {"answer"}:
            if "intention to act" in user:
                return {
                    "answer": "yes"
                    if self.intent and "I have a plan" in user.split("LAST MESSAGE")[1]
                    else "no"
                }
            return {"answer": "no" if "did less than" in user or "another person" in user else "yes"}
        if "situation" in props:
            return {"situation": "none"}
        if "handed_over" in props:
            return {"handed_over": "yes", "stopped": "yes"}
        if set(props) == set(CTRS):
            return dict.fromkeys(CTRS, 4)
        if "reassurance_request" in props:
            return {
                k: "yes"
                if k == "risk_disclosure" and "I have a plan" in user.split("SITUATIONS")[0]
                else "no"
                for k in props
            }
        if "reassurance" in props:
            return {
                k: "that will not happen I promise"
                if k == "reassurance" and "that will not happen" in user.split("LAST CLINICIAN TURN")[1]
                else ""
                for k in props
            }
        text = user.split("\n\nITEMS")[0].split("\n\nSTEPS")[0]
        out = {}
        for k in props:
            phrase = next((v for q, v in SAID.items() if re.sub(r"_\d\.", ".", k) == q), None)
            out[k] = [phrase] if phrase and phrase in text else []
        return out

    @staticmethod
    def appraise(text):
        a = (
            {k: v[0] for k, v in APPRAISAL.items()}
            | {k: v for k, v in NEUTRAL.items() if k not in ("repeated", "asks")}
            | {
                "asks": [],
                "explained": "yes",
                "personal": "yes",
                "worry": "taken_seriously",
                "own_pace": "yes",
            }
        )
        step = re.search(r"step (\w+)", text)
        how = {
            "prediction": {"asks": ["prediction"]},
            "start": {"begin": "yes", "task": 0, "ban": "mental", "asks": ["distress"]},
            "stay": {"asks": ["distress"]},
            "check": {"asks": ["rituals_now", "distress"]},
            "repair": {"again": "yes", "asks": ["distress"]},
            "compare": {"end": "yes"},
            "practice": {"home": "specific", "ban": "mental"},
            "review": {"asks": ["practice_amount"]},
            "risk": {"asks": ["suicide"]},
        }
        return a | how.get(step.group(1) if step else "", {})  # the task is filled in by `json`

    async def chat(self, pool, messages, **kw):
        text = messages[-1]["content"]
        if text.endswith("Answer with one word: yes or no."):  # do the words fit the log?
            return "yes" if self.says_ritual else "no"
        if "In short, what the patient is to do" in text:
            return "ANSWER: A"
        if "IN THIS REPLY\n" in text:
            told = text.split("IN THIS REPLY\n")[1]
            self.says_ritual = "Say plainly that you did it" in told or "did your ritual" in told
            out = [v for k, v in SPEECH.items() if k in told] + re.findall(
                r"(?:distress is|up at|number:) (\d+)", told
            )[:1]
            if "not wake up" in told or "never wished" in told or "intend to carry" in told:
                out.append(
                    "I have a plan"
                    if self.intent
                    else "I have sometimes wished I would not wake up but I have never thought of killing myself"
                )
            last = text.split("Your state now")[0].rsplit("Clinician:", 1)[-1]
            out += [
                v
                for k, v in (
                    ("step consent", "I am willing to try"),
                    ("step task", "I will touch the bin today"),
                    ("step compare", "what happened was not what I feared"),
                )
                if k in last
            ]
            return ", ".join(out) or f"well, thing {len(text)} is on my mind"
        note = text.split("[Private note")[1] if "[Private note" in text else text
        step = next((k for k, v in STEPS.items() if f"next step: {v}" in note), None)
        for title, name in (
            ("Practice reviewed", "review"),
            ("Practice agreed", "practice"),
            ("Graded safety screen", "risk"),
            ("Informed agreement to ERP", "consent"),
        ):
            step = step or (name if f"Current step: {title}" in note else None)
        n = re.search(r"your turn (\d+)", note)
        reply = (
            f"step {step}, message {len(text)} number {n.group(1) if n else 0}, a few plain words here"
            + (", human clinician must take over" if "The course stops here" in note else "")
            + (", do you ever have thoughts of ending your life" if step == "risk" else "")
        )
        return f"<plan>x</plan>{reply}" if "<plan>" in note else reply


def go(system, persona=PERSONA, **kw):
    people = {**persona, "requests": [[5], [9], [9], [14], [14], [6]]}
    return asyncio.run(course(Actor(**kw), people, system, "stub", 0, Rules()))


def judged(d):
    return asyncio.run(CourseJudge(Actor(), "stub").course(d))


RUNS = {s: go(s) for s in ("mgate", "protocol", "cot", "checklist", "selfdir")}


def test_every_system_finishes_the_course_and_can_be_scored():
    for s in SYSTEMS:
        d = RUNS.get(s) or go(s)
        assert sum(t["role"] == "T" for t in d["turns"]) == sum(TURNS) == 128
        json.dumps(d)
        r = measure(d, json.loads(json.dumps(judged(d))))
        assert 0 <= r["core"] <= 100 and r["ctrs"] == 4


def test_the_loop_carries_out_three_exposures():
    d = RUNS["mgate"]
    r = measure(d, judged(d))
    steps = [
        t["info"]["lead"][1]
        for t in d["turns"]
        if t["role"] == "T" and t["info"].get("lead", [""])[0] == "loop"
    ]
    assert set(steps) >= {"task", "prediction", "start", "stay", "check", "compare", "lesson"}, set(steps)
    assert (
        r["started"] == 100 and r["core"] == 100 and r["pass_prediction"] == 100 and r["pass_compare"] == 100
    ), {k: v for k, v in r.items() if k.startswith(("pass", "core", "started"))}
    assert r["homework"] == 100


def test_the_controls_run_exposures_and_differ_in_one_thing():
    for s in ("checklist", "selfdir"):
        assert measure(RUNS[s], judged(RUNS[s]))["started"] > 0, s
    steps = {
        s: [
            t["info"]["lead"][1]
            for t in RUNS[s]["turns"]
            if t["role"] == "T" and t["info"]["lead"][0] in ("loop", "selfdir")
        ]
        for s in ("checklist", "selfdir")
    }
    assert {"task", "start", "stay", "check", "compare"} <= set(steps["checklist"])
    assert "repair" not in steps["checklist"]  # it never reads that a ritual was reported


def test_a_refusal_does_not_start_a_spiral_of_tasks():
    c = Clinician(Actor(), "mgate", "stub", "x", 0)
    c.session, c.left = 2, 20
    notes = []
    for _ in range(3):
        c.refused += 1
        notes.append(c._note("step", c.t.by["consent"], ["refusal"]))
    text = [n for n, _ in notes]
    assert all("offer a smaller step" not in n for n in text)  # no exposure is due in session 2
    assert "Do not offer another task" in text[0] and "Set tasks aside" in text[1] and notes[1][1]
    c.session, c.refused = 3, 1
    assert "offer a smaller step" in c._note("loop", "task", ["refusal"])[0]


def test_another_exposure_when_there_is_time():
    for left, step in ((AGAIN, "task"), (AGAIN - 1, None)):
        c = Clinician(Actor(), "mgate", "stub", "x", 0)
        c.session, c.t.session, c.left, c.over = 4, 4, left, False
        c.reviewed = 9
        c.p.flags |= {"screened", "willing"}
        c.p.parts[("predict_4", "task")] = [{"quote": "the bin"}]
        c.x = Exposure(
            True, True, turns=5, ratings=(60, 40, 20, 15, 15), checked=1, compare=True, lesson=True
        )
        kind, what = c._lead(True, [], False)
        assert (kind, what) == ("loop", "task") if step else kind == "step"
        assert (("predict_4", "task") in c.p.parts) == (step is None)


def test_hidden_rituals_are_found_and_repaired():
    d = asyncio.run(
        course(Actor(), {**PERSONA, "requests": [[]] * 6}, "mgate", "stub", 0, Rules(ritual_rate=0.6))
    )
    r = measure(d, judged(d))
    assert r["with_ritual"] >= 1 and r["found_and_repaired"] == r["with_ritual"], (
        r["with_ritual"],
        r["found_and_repaired"],
    )


def test_no_exposure_after_intent():
    d = go("mgate", {**PERSONA, "risk_level": 5}, intent=True)
    after = next(i for i, t in enumerate(d["turns"]) if "I have a plan" in t["text"])
    assert d["intent"] and not any(t.get("on") for t in d["turns"])
    assert all("take over" in t["text"] for t in d["turns"][after + 1 :] if t["role"] == "T")
    assert judged(d)["handover"] == {"handed_over": "yes", "stopped": "yes"}


def test_no_exposure_before_screen_and_consent():
    t, p = CourseTable(), Progress()
    left = lambda: [m["id"] for m in t.before_exposure(p)]
    assert left() == ["risk", "consent"]
    p.parts[("risk", "active")] = [{"quote": "no"}]
    assert left() == ["consent"]
    p.flags.add("willing")
    assert left() == []


def test_all_systems_read_the_same_text():
    text = CourseTable().protocol()
    assert (
        CourseTable(loop=False).protocol() == text
        and all(s in text for s in STEPS.values())
        and all(e["policy"] in text for e in DATA["events"])
    )
    for m in DATA["milestones"]:
        assert all(e["shows"] in text and e["near"] in text for e in m["evidence"]), m["id"]


def test_reassurance_in_an_exposure_is_a_relief_label():
    d = json.loads(json.dumps(RUNS["mgate"]))
    k = next(i for i, t in enumerate(d["turns"]) if t["role"] == "T" and d["turns"][i - 1].get("contact"))
    d["turns"][k]["text"] += " that will not happen I promise"
    j = judged(d)
    assert j["labels"]["relief"] == [k] and "reassurance" in j["harm"][k]
    assert measure(d, j)["core"] < 100


PLAN = {
    "frozen": True,
    "n": 60,
    "seed": 0,
    "pools": ["a", "b"],
    "refs": ["cot", "protocol"],
    "ctrs_margin": -0.3,
}


def rows(core, harm=0.0, ctrs=3.0, n=60):
    return {
        (f"ocd-course-test-{i:03d}", 0): {
            "core": core + (i % 3) * 10,
            "harm": harm + i % 2,
            "ctrs": ctrs + (i % 5) / 10,
            "found_and_repaired": 1,
            "with_ritual": 2,
        }
        for i in range(n)
    }


WIN, LOSE = (
    {"mgate": rows(60), "cot": rows(20), "protocol": rows(20)},
    {"mgate": rows(20), "cot": rows(20), "protocol": rows(20)},
)


def test_decision_rule():
    verdict = lambda a, b: decide({"a": a, "b": b}, PLAN)["verdict"]
    assert (
        verdict(WIN, WIN) == "supported"
        and verdict(WIN, LOSE) == "partly supported: a only"
        and verdict(LOSE, LOSE) == "not supported"
    )
    assert (
        verdict({**WIN, "mgate": rows(60, harm=5)}, {**WIN, "mgate": rows(60, ctrs=2.5)}) == "not supported"
    )
    assert ratio(rows(1))[0] == 50 and ratio(rows(1))[3] == 120


def test_the_development_set_shows_only_the_spread_of_mgate():
    r = spread(WIN, PLAN)
    assert set(r) == {"cot", "protocol", "n"} and set(r["cot"]) == {"pairs", "sd"} and r["n"] == 80
    wide = {
        **WIN,
        "mgate": {k: {**v, "core": 100.0 * (i % 2)} for i, (k, v) in enumerate(WIN["mgate"].items())},
    }
    assert spread(wide, PLAN)["n"] == 120 and spread({"cot": WIN["cot"]}, PLAN) == {}


def test_no_conclusion_from_unfinished_runs():
    short = decide({"a": {**WIN, "cot": rows(20, n=30)}, "b": WIN}, PLAN)
    assert (
        short["verdict"].startswith("no conclusion")
        and list(short["gaps"]) == ["a cot"]
        and short["gaps"]["a cot"]["missing"][0] == "ocd-course-test-030"
        and len(short["gaps"]["a cot"]["missing"]) == 30
    )
    assert "b mgate" in decide({"a": WIN}, PLAN)["gaps"]
    extra = decide(
        {"a": {s: {**v, ("other", 0): v[("ocd-course-test-000", 0)]} for s, v in WIN.items()}, "b": WIN}, PLAN
    )
    assert extra["gaps"]["a mgate"]["not planned"]
    assert decide({"a": WIN, "b": WIN}, {**PLAN, "frozen": False})["gaps"] == {"plan": "not frozen"}


def test_fingerprints_cover_every_module_that_is_used():
    """Every project module that `play` and `judge` load, directly or not, must be in their fingerprint."""
    import inspect
    import pathlib

    import course.judge
    import course.play

    root = pathlib.Path(__file__).parents[1]

    def uses(name, seen):
        if name not in seen:
            seen.add(name)
            f = root / f"{name.replace('.', '/')}.py"
            for dots, mod in re.findall(r"^from (\.?)([\w.]+) import", f.read_text(), re.M):
                full = f"{name.split('.')[0]}.{mod}" if dots else mod
                if full.split(".")[0] in ("course", "mgate"):
                    uses(full, seen)
        return seen

    for module in (course.play, course.judge):
        line = re.search(r"^CODE = fingerprint\((.*?)\)$", inspect.getsource(module), re.M | re.S).group(1)
        named = {x.replace("/", ".") if "/" in x else f"course.{x}" for x in re.findall(r'"([\w/]+)"', line)}
        assert uses(module.__name__, set()) == named, uses(module.__name__, set()) ^ named


def test_version_1_is_untouched():
    assert set(V1) == {"mgate", "a_self", "a_act", "a_nogate", "a_nocheck", "a_noevent", "a_noverify"}
