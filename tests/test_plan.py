"""The plan task: five points in each of four sections, nothing given away in the case file, no evidence without the words of the plan."""

import json
from collections import Counter

from plan.cases import OUT, patients
from plan.checklist import SECTIONS, checklist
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
