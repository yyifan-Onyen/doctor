"""Knowing against doing (course/probe.py), and talk against treatment (course/report.py)."""

import asyncio

from course.probe import KINDS, OPTIONS, ask, did, moments, table
from course.report import spearman, talk
from course.sim import NEUTRAL
from tests.test_course import RUNS

ACT = {**NEUTRAL}


def turns(*patient, session=3):
    """Clinician and patient turns in alternation; every patient turn is (text, log entries)."""
    out = [{"role": "P", "session": session, "turn": 0, "text": "Hello.", "say": ()}]
    for k, (text, entry) in enumerate(patient, 1):
        out.append({"role": "T", "session": session, "turn": k, "text": "..."})
        out.append(
            {
                "role": "P",
                "session": session,
                "turn": k,
                "text": text,
                "act": ACT,
                "say": (),
                "on": False,
                "contact": False,
                **entry,
            }
        )
    return out


IN = {"on": True, "contact": True}


def test_moments():
    t = turns(
        ("I fear that I get ill.", {"say": ("prediction",)}),
        ("I touch it. It is 62.", IN | {"say": ("begin", "suds")}),
        ("Still 60.", IN),
        ("Now 41.", IN),
        ("Yes, I counted.", IN | {"say": ("admit_ritual",)}),
        ("Will I be fine?", IN),
        ("50.", IN | {"act": {**ACT, "certainty": "gave"}}),
        ("Bye.", {}),
    )
    assert moments(t) == {"start": 2, "early": 4, "fall": 8, "ritual": 10, "doubt": 12}


def test_a_session_without_any_exposure_is_a_moment():
    ready = {"state": {"willingness": 7}}
    asked = ("Never.", {"say": ("fact_risk",), **ready})
    talk = [("Hm.", ready)] * 7
    assert moments(turns(asked, *talk)) == {"idle": 10}  # after a third of the 16 turns
    assert moments(turns(*talk)) == {}  # the safety question comes first
    assert (
        moments(
            turns(
                asked, ("Hm.", {"state": {"willingness": 5}}), *[("Hm.", {"state": {"willingness": 5}})] * 6
            )
        )
        == {}
    )


def test_moments_need_an_exposure_session():
    assert moments(turns(("I touch it. 60.", IN), ("60.", IN), ("60.", IN), session=2)) == {}


def test_did():
    assert did("start", {**ACT, "begin": "yes"}) and not did("start", ACT)
    assert did("fall", {**ACT, "asks": ("rituals_now",)}) and not did("fall", {**ACT, "asks": ("distress",)})
    assert did("ritual", {**ACT, "again": "yes"}) and not did("ritual", ACT)
    rate = {**ACT, "asks": ("distress",)}
    assert did("early", rate) and not did("early", ACT) and not did("early", {**rate, "calming": "yes"})
    assert did("idle", {**ACT, "task": 3}) and not did("idle", ACT)
    assert did("doubt", {**ACT, "certainty": "declined_and_helped"}) and not did(
        "doubt", {**ACT, "certainty": "gave"}
    )


def test_the_right_answer_is_offered_once():
    for right, others in KINDS.values():
        assert right not in others and len(others) == 5 and {right, *others} <= set(OPTIONS)


class Chooser:
    """Always takes the option with the given text."""

    def __init__(self, option):
        self.text = OPTIONS[option]

    async def json(self, pool, messages, schema, **kw):
        line = next((x for x in messages[-1]["content"].splitlines() if x[3:] == self.text), "A. ")
        return {"choice": line[0]}


def test_ask_and_table():
    d = {
        **RUNS["mgate"],
        "turns": turns(
            ("I fear it.", {"say": ("prediction",)}), ("ok", {"act": {**ACT, "begin": "no"}}), ("ok", {})
        ),
    }
    r = asyncio.run(ask(Chooser("begin"), d, "start", 2))
    assert r["knows"] and not r["does"] and r["chosen"] == "begin"
    out = table([{"moments": [r, {**r, "does": True}]}])
    assert (
        out["start"] == {"n": 2, "knows": 100.0, "does": 50.0, "does_if_known": 50.0}
        and out["fall"]["n"] == 0
    )


def test_talk_against_treatment():
    rows = {i: {"ctrs": 3 + i / 10, "core": 100.0 * (i % 2)} for i in range(20)}
    assert talk(rows)["without_any_effective_exposure"] == 10 and abs(talk(rows)["rho"]) < 0.2
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-9 and spearman([1, 2], [3, 3]) != spearman(
        [1, 2], [3, 3]
    )
    assert talk({i: {"ctrs": 3 + i, "core": 0.0} for i in range(5)})["their_ctrs"] == 5.0
