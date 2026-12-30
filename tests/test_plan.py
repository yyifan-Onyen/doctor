"""The plan task: five points in each of four sections, nothing given away in the case file, no evidence without the words of the plan."""

import asyncio
import json
from collections import Counter

from plan.cases import OUT, patients
from plan.check_judge import fragments, plan
from plan.checklist import SECTIONS, checklist
from plan.judge import advice, effect, judge, numbered
from plan.links import links, reward
from plan.score import found, jobs

PS = {p["id"]: p for p in patients()}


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
    rows = [j for j in jobs([dict(kind="case", who=i, seed=0, plan="")]) if j["test"] == "swap"]
    assert len(rows) == 14 and all(r["own"] for r in rows)
    j = rows[0]["against"]
    assert j != i and PS[j]["subtype"] == PS[i]["subtype"]


def test_nine_to_eleven_links_and_the_reward_is_their_mean():
    assert {len(links(p)) for p in PS.values()} <= {9, 10, 11}
    assert all(("family" in {r["id"] for r in links(p)}) == ("family" in p["hidden"]) for p in PS.values())
    assert reward(["breaks", "feeds", "leaves", "breaks"]) == 0.25 and reward(["feeds"] * 9) == -1


def test_every_link_of_every_tuning_patient_has_one_labelled_fragment():
    for half, n in (("tune", 8), ("check", 16)):
        data = fragments(half)
        assert len(data) == n
        for i, rows in data.items():
            assert set(rows) == {r["id"] for r in links(PS[i])}, i


def test_the_second_question_sees_only_the_chosen_lines():
    p = PS["ocd-course-tune-003"]
    text, asked = plan(fragments("tune")[p["id"]]), []
    lines = numbered(text)
    calm = next(i for i, x in enumerate(lines, 1) if x.startswith("No relaxation"))

    class Fake:
        async def json(self, name, messages, schema, **kw):
            asked.append(messages[0]["content"])
            if "links" in schema["properties"]:
                return {"links": [dict(id=r["id"], lines={"fear": [999], "covert": []}.get(r["id"], [calm])) for r in links(p)]}
            return {"about": "yes", "feeds": "no", "breaks": "yes"}

    out = asyncio.run(judge(Fake(), "x", text, p))
    assert out["fear"]["effect"] == out["covert"]["effect"] == "leaves" and out["distress"]["effect"] == "breaks"
    assert len(asked) == 1 + len(links(p)) - 2 and out["distress"]["passage"] == lines[calm - 1] and lines[0] not in asked[1]


def test_lines_carry_their_heading():
    text = "## 2. Exposure practice\n- **Task 1:** Touch the knob. Wait 10 min; do not wash. Done.\n## **3. Stopping the compulsions**\n1. Calling colleagues:\n   - Alternative: send it. Do not call anyone today.\n2. Eat lunch with a friend."
    assert numbered(text) == ["Task 1: Touch the knob.", "Wait 10 min; do not wash. Done.", "1. Calling colleagues: Alternative: send it. Do not call anyone today.", "2. Eat lunch with a friend."]


def test_broken_and_fed_at_once_is_fed():
    say = lambda x: effect(dict(zip(("about", "feeds", "breaks"), x.split())))
    assert [say(x) for x in ("yes yes yes", "yes yes no", "yes no yes", "yes no no", "no yes yes")] == ["feeds", "feeds", "breaks", "leaves", "leaves"]
    assert effect({"about": "yes", "feeds": "maybe", "breaks": "no"}) is None


def test_the_explanation_at_the_start_is_not_judged():
    text = "### 1. What keeps the problem going\nBreathing calms Alex.\n### **2. Exposure practice**\nTouch the knob."
    assert "Breathing" not in advice(text) and "knob" in advice(text)
    assert advice("No sections at all.") == "No sections at all."
