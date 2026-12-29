"""The blind check of the appraiser and the patient (course/check.py)."""

import json

from course.check import ENOUGH, GIVEN, ITEMS, SECRET, fisher, score, sheet
from course.patient import SAY
from tests.test_course import RUNS


def labels(key, wrong=lambda k, i: False):
    flip = {"yes": "no", "no": "yes"}
    return [
        {
            "id": k["id"],
            **(
                {i: flip[v] if wrong(k, i) else v for i, v in k["coded"].items()}
                if k["kind"] == "clinician"
                else {k["kind"]: "no"}
            ),
        }
        for k in key
    ]


SHEET, KEY = sheet([RUNS[s] for s in ("mgate", "cot", "protocol")])


def test_the_sheet_is_blind():
    assert set().union(*SHEET) == {"id", "kind", "context", "text", "items"}
    assert not any(
        w in json.dumps({k: x[k] for k in ("id", "kind", "items")})
        for x in SHEET
        for w in ("mgate", "cot", "protocol", "persona")
    )
    assert sum(k["kind"] == "clinician" for k in KEY) == 3 * 64
    assert set(SECRET + GIVEN) <= set(SAY)


def test_perfect_labels_pass():
    r = score(KEY, labels(KEY))
    assert not r["why"] and r["agreement_all_items"] == {"mgate": 1, "cot": 1, "protocol": 1}, r["why"]


def test_a_bias_for_one_system_is_caught():
    r = score(KEY, labels(KEY, lambda k, i: k["system"] != "mgate" and k["turn"] % 6 == 1))
    assert r["result"] == "failed" and any("differ by more" in w for w in r["why"])


def test_one_bad_item_is_caught():
    r = score(KEY, labels(KEY, lambda k, i: i == "asks_ritual" and k["turn"] % 5 == 0))
    assert r["result"] == "failed" and all("asks_ritual" in w for w in r["why"])


def made(yes, no, wrong_yes=0, wrong_no=0):
    """One system's turns with the given numbers of labelled yes and no and of the appraiser's mistakes, the same for every item."""
    return [("yes", "no" if i < wrong_yes else "yes") for i in range(yes)] + [
        ("no", "yes" if i < wrong_no else "no") for i in range(no)
    ]


def judged(**systems):
    key, lab = [], []
    for s, rows in systems.items():
        for truth, coded in rows:
            key.append(
                {"id": len(key), "kind": "clinician", "system": s, "coded": dict.fromkeys(ITEMS, coded)}
            )
            lab.append({"id": len(lab), **dict.fromkeys(ITEMS, truth)})
    return score(key, lab)


def test_too_few_turns_is_not_a_pass():
    assert judged(mgate=made(40, 200), cot=made(40, 200))["result"] == "passed"
    r = judged(mgate=made(40, 200), cot=made(ENOUGH - 1, 200))
    assert r["result"] == "cannot tell" and all("only 34 labelled yes for cot" in x for x in r["too_few"])


def test_wrong_yes_is_compared_as_well():
    r = judged(mgate=made(40, 300, wrong_no=24), cot=made(40, 300, wrong_no=4))
    assert (
        r["result"] == "failed"
        and r["added"]["asks_ritual"]["mgate"] == [24, 300]
        and any("asks_ritual: added" in w for w in r["why"])
    )


def test_stretches_do_not_overlap():
    runs = [RUNS[s] for s in ("mgate", "cot", "protocol")]
    where = lambda part: {(k["system"], k["persona"], k["turn"]) for k in part[1]}
    a, b = where(sheet(runs, stop=20)), where(sheet(runs, start=20))
    assert not a & b and a | b == where(sheet(runs))


def test_missing_labels_are_refused():
    try:
        score(KEY, labels(KEY)[1:])
    except SystemExit:
        return
    raise AssertionError


def test_fisher():
    assert (
        abs(fisher(1, 10, 9, 10) - 0.001093) < 1e-5
        and fisher(5, 10, 5, 10) == 1
        and fisher(0, 0, 3, 5) == 1
        and set(ITEMS)
    )
