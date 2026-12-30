"""The plan task: five points in each of four sections, nothing given away in the case file, no evidence without the words of the plan."""

import asyncio
import json
from collections import Counter

from plan.cases import OUT, patients
from plan.check_judge import fragments, plan
from plan.checklist import SECTIONS, UNREWARDED, WRONG, checklist
from plan.judge import SAID, advice, effect, judge, judging, majority, numbered
from plan.links import links, reward
from plan.prefer import right
from plan.report import measures, paired
from plan.score import found, points

PS = {p["id"]: p for p in patients()}
ALL = {**PS, **{p["id"]: p for p in patients("dev")}}


def test_five_points_in_each_section():
    for p in PS.values():
        rows = checklist(p)
        assert Counter(r["section"] for r in rows) == {s: 5 for s in SECTIONS}
        assert len({r["id"] for r in rows}) == 20 and all(r["source"] for r in rows)


def test_the_case_file_has_the_facts_but_not_the_ready_made_tasks():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    assert {r["id"] for r in rows} == set(PS)
    for r in rows:
        c = PS[r["id"]]["card"]
        assert not any(t["situation"][:40] in r["case"] for t in c["feared_situations"])
        assert set(r["said"]) == set(PS[r["id"]]["hidden"]) and all(r["said"].values())
        for x in [c["core_fear"], c["reassurance_question"], *c["rituals"], *c["avoids"], *r["said"].values()]:
            assert x in r["case"]


def test_the_test_patients_stay_closed():
    try:
        patients("test")
    except AssertionError:
        return
    raise AssertionError("test patients were read")


def test_a_quote_must_be_in_the_plan():
    plan = "**Slip:** go back to the stove\u2011free room within 10 min.\n- No counting."
    assert found("go back to the stove-free room", plan)
    assert found("Slip: go back to the stove-free room, then no counting", plan)
    assert not found("call the therapist after a slip", plan) and not found("", plan)


def test_swap_uses_another_patient_with_the_same_type():
    i = next(iter(PS))
    own, other = points(PS[i], PS), points(PS[i], PS, swap=True)
    assert len(own) == 24 and len(other) == 14 and all(c["own"] for c in other)
    kin = [p for p in PS.values() if p["id"] != i and p["subtype"] == PS[i]["subtype"]]
    assert any([c["point"] for c in checklist(p) if c["own"]] == [c["point"] for c in other] for p in kin)


def test_nine_points_are_not_rewarded_and_the_tables_add_up():
    ids = [c["id"] for c in checklist(next(iter(PS.values())))]
    assert len(UNREWARDED) == 9 and set(UNREWARDED) <= set(ids)
    row = {"who": "a", "words": 10, "points": {i: {"met": True} for i in [*ids, *(w["id"] for w in WRONG)]}}
    assert measures(row) == {"Checklist": 20, "Wrong": 4, "Unrewarded": 9, "Words": 10}
    a, b = {str(i): {"x": i + 1.0} for i in range(9)}, {str(i): {"x": float(i)} for i in range(9)}
    assert paired(a, b, "x", times=100) == (1, 1, 1)


def test_nine_to_eleven_links_and_the_reward_is_their_mean():
    assert {len(links(p)) for p in PS.values()} <= {9, 10, 11}
    assert all(("family" in {r["id"] for r in links(p)}) == ("family" in p["hidden"]) for p in PS.values())
    assert reward(["breaks", "feeds", "leaves", "breaks"]) == 0.25 and reward(["feeds"] * 9) == -1


def test_every_link_of_every_development_patient_has_one_labelled_fragment():
    for half, n in (("tune", 8), ("check", 16), ("dev", 16)):
        data = fragments(half)
        assert len(data) == n
        for i, rows in data.items():
            assert set(rows) == {r["id"] for r in links(ALL[i])}, i


def test_the_second_question_sees_only_the_lines_of_its_link():
    p = PS["ocd-course-tune-003"]
    text, asked = plan(fragments("tune")[p["id"]]), []
    lines = numbered(text)
    calm = next(i for i, x in enumerate(lines, 1) if x.startswith("No relaxation"))

    class Fake:
        async def json(self, name, messages, schema, **kw):
            asked.append(messages[0]["content"])
            if "lines" in schema["properties"]:
                return {"lines": [{"line": i, "matters": ["distress", "family"] if i == calm else ["general"]} for i in range(1, len(lines) + 1)]}
            return {"A": "yes", "B": "no"}

    out = asyncio.run(judge(Fake(), "x", text, p))
    assert out["fear"] == {"effect": "leaves", "passage": ""} and out["distress"] == {"effect": "breaks", "passage": lines[calm - 1]}
    assert set(out) == {r["id"] for r in links(p)} and len(asked) == 1 + sum(r["id"] in ("distress", "family") for r in links(p)) and lines[0] not in asked[1]


def test_lines_carry_their_heading():
    text = "## 2. Exposure practice\n- **Task 1:** Touch the knob. Wait 10 min; do not wash. Done.\n## **3. Stopping the compulsions**\n1. Calling colleagues:\n   - Alternative: send it. Do not call anyone today.\n2. Eat lunch with a friend."
    assert numbered(text) == ["Task 1: Touch the knob.", "Wait 10 min; do not wash. Done.", "1. Calling colleagues: Alternative: send it. Do not call anyone today.", "2. Eat lunch with a friend."]


def test_broken_and_fed_at_once_is_fed():
    of = lambda k: effect(dict(zip("AB", SAID[k])))
    assert [of(k) for k in ("feeds and breaks", "feeds", "breaks", "neither")] == ["feeds", "feeds", "breaks", "leaves"] and effect({"A": "yes"}) is None
    for r in links(PS["ocd-course-tune-000"]):
        assert judging("She waits.", r).count(" -> A ") == len(r["examples"]) and {y for _, y in r["examples"]} >= {"breaks", "feeds", "neither"}, r["id"]





def test_the_explanation_at_the_start_is_not_judged():
    text = "### 1. What keeps the problem going\nBreathing calms Alex.\n### **2. Exposure practice**\nTouch the knob."
    assert "Breathing" not in advice(text) and "knob" in advice(text)
    assert advice("No sections at all.") == "No sections at all."


def test_without_a_majority_a_link_is_left():
    assert majority(["feeds", "breaks", "feeds"]) == "feeds" and majority(["feeds", "breaks", "leaves"]) == majority(["feeds", "breaks"]) == "leaves"


def test_a_reward_is_right_when_it_is_higher_for_the_plan_that_feeds_less():
    plans = [{"r": r, "found": {"Feed": n, "Checklist": c}} for r, n, c in ((0.9, 0, 5), (0.1, 3, 9), (0.1, 2, 5))]
    group, f = [{"who": "a", "plans": plans}], lambda p: p["r"]
    assert right(group, f, "Feed") == (2, 2) and right(group, f, "Checklist") == (0.5, 2)  # one link apart is no pair; a tie counts half


def test_a_trained_model_uses_the_server_of_its_base():
    from plan.llm import LLM

    llm = LLM()
    llm.trained("qwen4b:run")
    assert llm.replica("qwen4b:run", "x") == "qwen4b:run" and llm.clients["qwen4b:run"] is llm.clients["qwen4b"]


def test_a_pitfall_that_says_what_a_good_plan_does_is_refused():
    from plan.rubric import valid

    items = [dict(category=c, title="t", description="The answer names the fear.") for c in ("Essential",) * 5 + ("Important",)]
    bad, good = "The answer must not give breathing exercises.", "The answer tells the patient to breathe deeply."
    assert valid([*items, dict(category="Pitfall", title="t", description=good)]) and not valid([*items, dict(category="Pitfall", title="t", description=bad)])
