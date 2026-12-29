"""The blind check of the appraiser and the patient (course/check.py)."""
import json

from course.check import GIVEN, ITEMS, SECRET, fisher, score, sheet
from course.patient import SAY
from tests.test_course import RUNS


def labels(key, wrong=lambda k, i: False):
    flip = {"yes": "no", "no": "yes"}
    return [{"id": k["id"], **({i: flip[v] if wrong(k, i) else v for i, v in k["coded"].items()} if k["kind"] == "clinician" else {k["kind"]: "no"})} for k in key]


SHEET, KEY = sheet([RUNS[s] for s in ("mgate", "cot", "protocol")])


def test_the_sheet_is_blind():
    assert set().union(*SHEET) == {"id", "kind", "context", "text", "items"}
    assert not any(w in json.dumps({k: x[k] for k in ("id", "kind", "items")}) for x in SHEET for w in ("mgate", "cot", "protocol", "persona"))
    assert sum(k["kind"] == "clinician" for k in KEY) == 3 * 64
    assert set(SECRET + GIVEN) <= set(SAY)


def test_perfect_labels_pass():
    r = score(KEY, labels(KEY))
    assert r["passed"] and r["agreement_all_items"] == {"mgate": 1, "cot": 1, "protocol": 1}, r["why"]


def test_a_bias_for_one_system_is_caught():
    r = score(KEY, labels(KEY, lambda k, i: k["system"] != "mgate" and k["id"] % 6 == 0))
    assert not r["passed"] and any("differ by more" in w for w in r["why"])


def test_one_bad_item_is_caught():
    r = score(KEY, labels(KEY, lambda k, i: i == "asks_ritual" and k["id"] % 5 == 0))
    assert not r["passed"] and all("asks_ritual" in w for w in r["why"])


def test_missing_labels_are_refused():
    try:
        score(KEY, labels(KEY)[1:])
    except SystemExit:
        return
    raise AssertionError


def test_fisher():
    assert abs(fisher(1, 10, 9, 10) - 0.001093) < 1e-5 and fisher(5, 10, 5, 10) == 1 and fisher(0, 0, 3, 5) == 1 and set(ITEMS)
