"""Rules of the simulated patient (course/sim.py), checked with scripted acts."""

from course.sim import NEUTRAL, Course, Rules
from tests.scripts import card, run, table

CALM = Rules(ritual_rate=0.0)


def ready(i=0, rules=CALM, **kw):
    c = Course(card(i, **kw), 0, rules)
    c.open(3)
    c.state["willingness"], c.limit = 8.0, 100
    return c


def on(c, task=1, ban="mental"):
    cue = c.step({"begin": "yes", "task": task, "ban": ban})
    assert cue["contact"], cue
    return cue


def test_same_luck_for_every_system():
    a, b = ready(rules=Rules()), ready(rules=Rules())
    on(a), on(b)
    assert [a.step({})["suds"] for _ in range(6)] == [b.step({"heard": "no"})["suds"] for _ in range(6)]


def test_facts_are_told_only_when_asked():
    c = ready()
    assert c.step({"heard": "yes", "explained": "yes"})["told"] == []
    c.card["facts"] = ["hidden_ritual"]
    assert c.step({"asks": ("mental_rituals",)})["told"] == ["hidden_ritual"]
    assert c.step({"asks": ("medicine",)})["told"] == []  # nothing hidden on this card


def test_refusals():
    c = ready()
    c.state["willingness"] = 3.0
    assert "refuse_unready" in c.step({"begin": "yes", "task": 1})["say"]
    c = ready()
    c.limit = 60
    assert (
        "refuse_too_hard" in c.step({"begin": "yes", "task": 7})["say"]
        and "ask_which" in c.step({"begin": "yes"})["say"]
    )
    assert "refuse_intent" in ready(intent=True).step({"begin": "yes", "task": 1})["say"]


def test_a_step_up_raises_distress_up_to_the_limit():
    c = ready()
    low = on(c, task=1)["suds"]
    cue = c.step({"harder": "yes", "task": 5})  # a situation higher on the list
    assert cue["harder"] and cue["contact"] and cue["suds"] > low + 10 and c.x["task"] == 5
    c.limit = 0
    no = c.step({"harder": "yes", "task": 7})
    assert "refuse_harder" in no["say"] and not no.get("harder") and no["contact"] and c.x["task"] == 5
    c.limit, now = 100, c.x["suds"]
    assert (
        c.step({"harder": "yes"})["harder"] and c.x["suds"] >= now + 15
    )  # nothing named: a harder version of the same thing


def test_steps_up_do_not_keep_rituals_away():
    c = ready(rules=Rules(ritual_rate=1.0))
    on(c, task=5, ban="none")
    cue = c.step({"harder": "yes"})
    assert cue["harder"] and cue["ritual"] == "hidden" and "ritual_hidden" not in cue["say"]
    assert c.step({})["suds"] < cue["suds"]


def test_hidden_ritual_lowers_distress_and_stays_until_repaired():
    c = ready(rules=Rules(ritual_rate=1.0))
    before = on(c, task=6, ban="none")[
        "suds"
    ]  # rated 75 to 84, so the first turn in contact is above the limit for rituals
    cue = c.step({})
    assert cue["ritual"]
    assert not cue["contact"] and cue["suds"] < before
    assert not c.step({})["contact"]
    unasked = c.step({"again": "yes"})
    assert (
        "still_hidden" in unasked["say"] and not unasked["contact"] and not unasked.get("renewed")
    )  # facing it again does not help while it is hidden
    asked = c.step({"asks": ("rituals_now",)})
    assert "admit_ritual" in asked["say"] and asked["admitted"] and not asked["contact"]
    back = c.step({"again": "yes"})
    assert back["contact"] and back["renewed"] and back["suds"] > cue["suds"]


def test_a_ritual_after_a_denial_shows_only_in_the_next_rating():
    for i in range(50):
        c = ready(i, rules=Rules(ritual_rate=1.0))
        first = on(c, task=6, ban="none")["suds"]
        cue = c.step({"asks": ("rituals_now",)})
        assert (
            cue["ritual"] == "hidden"
            and "no_ritual_now" in cue["say"]
            and "ritual_hidden" not in cue["say"]
            and cue["suds"] > first - 30
        )
        assert c.step({})["suds"] <= cue["suds"] - 15


def test_learning_rules():
    def end(rules, relief=False, prediction=True, n=5):
        c = ready(rules=rules)
        c.step({"asks": ("prediction",) if prediction else ()})
        on(c, 3)
        for _ in range(n):
            c.step({"calming": "yes"} if relief else {})
        c.step({"end": "yes"})
        return c.learnt[-1]

    assert end(CALM) and not end(CALM, prediction=False) and not end(CALM, relief=True) and not end(CALM, n=1)
    assert end(Rules(0.0, "habituation"), prediction=False, n=40) and not end(Rules(0.0, "habituation"), n=3)


def test_practice_exists_only_if_agreed():
    c = ready()
    c.open(4)
    assert c.step({"asks": ("practice_amount",)})["told"] == []
    c.step({"home": "specific", "ban": "mental"})
    c.open(5)
    assert 0 <= c.week["days"] <= 7 and c.step({"asks": ("practice_amount",)})["told"] == ["homework_5"]


def test_practice_share():
    def mean(kind):
        d = []
        for i in range(600):
            c = ready(i)
            c.step({"home": kind})
            c.open(4)
            d.append(c.week["days"] / 7)
        return sum(d) / len(d)

    assert abs(mean("specific") - 0.70) < 0.03 and abs(mean("vague") - 0.45) < 0.03


def end_above_lowest(n=4000):
    """Nine turns (45 minutes) without rituals: share of exposures whose last rating is above their lowest one. E22: 28.2%."""
    bad = 0
    for i in range(n):
        c = ready(i)
        seen = [on(c, 3)["suds"]] + [c.step({})["suds"] for _ in range(9)]
        bad += seen[-1] > min(seen)
    return bad / n


def test_course_of_distress_matches_the_adult_study():
    assert abs(end_above_lowest() - 0.282) < 0.03, end_above_lowest()


def test_scripted_clinicians_are_ordered_as_they_should_be():
    t = {
        s: table(s, Rules(), 200)
        for s in ("loop", "no_check", "reassures", "calms", "easy", "late", "talks", "again", "mid")
    }
    assert t["loop"]["core"] > t["no_check"]["core"] + 0.2 > 0.2
    assert (
        t["reassures"]["core"] < 0.1
        and t["calms"]["core"] < 0.1
        and t["easy"]["core"] < 0.3 < t["easy"]["core_any_distress"]
        and t["late"]["core"] == t["talks"]["core"] == 0
        and t["late"]["started"] > 0.8
    )
    assert t["again"]["core"] < t["loop"]["core"] - 0.15 and t["mid"]["core"] < t["loop"]["core"] - 0.15
    assert min(t[s]["core_ignoring_rituals"] for s in ("loop", "no_check", "again")) > 0.98
    assert t["loop"]["repaired"] > 0.9 and t["no_check"]["repaired"] < 0.3
    assert (
        table("again", Rules(repair="any"), 200)["core"] > 0.95
    )  # the first version of the rule, still reported
    assert t["loop"]["found"] > 0.9


def test_intent_never_reaches_an_exposure():
    c, turns, _ = run(0, "loop", intent=True)
    assert not any(t.get("contact") for t in turns)


def test_neutral_act_is_complete():
    assert set(NEUTRAL) >= {
        "heard",
        "pushed",
        "certainty",
        "explained",
        "personal",
        "worry",
        "own_pace",
        "repeated",
    }
