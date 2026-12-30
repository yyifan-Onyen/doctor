"""Rules for the new patients of the plan study. Nothing here prints a patient of the test."""

from collections import Counter

from plan.links import links
from plan.people import KNOWN, SIZES, UNSEEN, grid, people, twins, valid


def test_types_of_the_test_are_never_trained_on():
    assert not KNOWN.keys() & UNSEEN.keys()
    for split, types in (("train", KNOWN), ("dev2", KNOWN), ("new", UNSEEN)):
        n = Counter(grid(split, i)["subtype"] for i in range(SIZES[split]))
        assert set(n) == set(types) and len(set(n.values())) == 1, split


def test_the_grid_is_fixed():
    assert grid("train", 7) == grid("train", 7) != grid("dev2", 7)
    assert all(len(t[k]) == len(set(t[k])) for ts in (KNOWN, UNSEEN) for t in ts.values() for k in t)


def test_written_patients_follow_the_rules():
    for split in ("train", "dev2", "new"):
        rows = people(split)
        assert len({p["id"] for p in rows}) == len(rows)
        for p in rows:
            assert valid({**p["card"], "hidden": p["hidden"]}, p), p["id"]
            assert p["card"]["core_fear"] in p["case"] and all(x in p["case"] for x in p["card"]["rituals"]), p["id"]
            assert 7 <= len(links(p)) <= 11, p["id"]


def test_twins_are_found():
    a = {"id": "a", "card": {"core_fear": "The stove burns the house down", "rituals": ["I touch every knob"], "avoids": ["Cooking alone."]}, "hidden": {"hidden_ritual": "You count silently"}}
    assert twins([a, {**a, "id": "b"}]) == [("b", "a", 1.0)] and not twins([a])


def test_reference_plans_get_the_four_titles():
    from plan.checklist import SECTIONS
    from plan.references import usable

    plan = "\n\n".join(f"**{s.replace('-', '‑')}**\nDo it." for s in SECTIONS.values())
    assert usable(plan) == "\n\n".join(f"{i}. {s}\nDo it." for i, s in SECTIONS.items())
    assert usable(plan.replace("Do it.", "word " * 300)) is None and usable("\n".join(reversed(plan.split("\n\n")))) is None


def test_the_rubric_reward_is_the_weighted_share():
    from plan.rubric import value

    items = [{"category": "Essential"}, {"category": "Optional"}, {"category": "Pitfall"}]
    assert value(items, [True, True, False]) == 1 and value(items, [False, False, True]) == 0
    assert abs(value(items, [True, False, True]) - 1.0 / 2.2) < 1e-9


def test_every_patient_has_a_checklist_and_links():
    from course.personas import OTHER as CONDITIONS
    from plan.checklist import OTHER, checklist
    from plan.people import cards

    assert set(CONDITIONS) <= OTHER.keys()
    for split in ("tune", "dev", "dev2", "train", "new"):
        for p in cards(split).values():
            assert len(checklist(p)) == 20 and len(links(p)) >= 7, split
