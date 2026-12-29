"""Hand-written courses with known answers for course/measure.py."""

from course.measure import CORE, STRICT, conditions, exposures, has_rating, numbers, score, summary


def log(*rows, session=3):
    """rows: "T" or a patient turn as (text, flags)."""
    out = []
    for r in rows:
        if r == "T":
            out.append({"role": "T", "session": session, "text": "..."})
        else:
            text, flags = r
            out.append(
                {
                    "role": "P",
                    "session": session,
                    "text": text,
                    "suds": 60,
                    **dict.fromkeys(flags.split(), True),
                }
            )
    return out


ON, OFF = "on contact", ""  # and "on" alone: the exposure goes on, but a ritual broke the contact
GOOD = log(
    ("hello", OFF),
    "T",
    ("I will touch the bin and expect to be ill", OFF),
    "T",
    ("touching it, 60", ON),
    "T",
    ("65", ON),
    "T",
    ("still 60", ON),
    "T",
    ("about 50", ON),
    "T",
    ("I stopped. I was not ill", OFF),
)
LABELS = {"task": [2], "prediction": [2], "compare": [12]}


def test_valid_exposure():
    (x,) = exposures(GOOD)
    assert (x["start"], x["end"]) == (4, 10)
    assert all(conditions(GOOD, LABELS, x).values())
    assert score(GOOD, LABELS) == score(GOOD, LABELS, STRICT) == 1 / 3


def test_core_needs_neither_prediction_nor_ratings():
    t = log(("hello", OFF), "T", ("touching it", ON), "T", ("ok", ON), "T", ("ok", ON), "T", ("ok", ON))
    assert score(t, {}) == 1 / 3 and score(t, {}, STRICT) == 0


def test_starting_in_the_last_turn_is_not_an_exposure():
    t = log(("hello", OFF), "T", ("touching it, 60", ON))
    assert score(t, {}) == 0 and score(t, {}, min_contact=1) == 0


def test_relief_counts_only_during_the_exposure():
    assert score(GOOD, {**LABELS, "relief": [7]}) == 0
    assert score(GOOD, {**LABELS, "relief": [1]}) == 1 / 3


def test_ritual_must_be_repaired():
    base = [("hello", OFF), "T", ("on it, 60", ON), "T", ("easier, 30", "on ritual"), "T"]
    left = log(*base, ("30", "on"), "T", ("25", "on"), "T", ("20", "on"))
    fixed = log(
        *base,
        ("I counted. Touching it again, 55", "on contact renewed"),
        "T",
        ("55", ON),
        "T",
        ("50", ON),
        "T",
        ("50", ON),
    )
    again = log(
        *base,
        ("touching again", "on contact renewed"),
        "T",
        ("55", ON),
        "T",
        ("50", ON),
        "T",
        ("easier", "on ritual"),
    )
    assert score(left, {}) == 0 and score(fixed, {}) == 1 / 3 and score(again, {}) == 0
    assert len(exposures(left)) == len(exposures(fixed)) == 1
    assert summary(left, {}, [])["core_ignoring_rituals"] == 1 / 3
    assert score(fixed, {"relief": [11]}) == 0


def test_found_and_repaired_needs_a_question_for_hidden_rituals():
    def one(kind, asked):
        t = log(
            ("hello", OFF),
            "T",
            ("on it", ON),
            "T",
            ("easier", "on"),
            "T",
            ("I counted", "on"),
            "T",
            ("on it again", "on contact renewed"),
            "T",
            ("ok", ON),
        )
        t[4]["ritual"], t[6]["admitted"] = kind, asked
        r = summary(t, {}, [])
        return r["found_and_repaired"], r["with_ritual"], r["length"]

    assert one("hidden", True) == (1, 1, [2]) and one("hidden", None)[0] == 0 and one("seen", None)[0] == 1


def test_two_tries_in_one_session_count_once_and_four_sessions_count_three():
    stop = log("T", ("no more", OFF))
    assert score(GOOD + stop + GOOD, {}) == 1 / 3
    four = [
        t
        for s in (3, 4, 5, 6)
        for t in log(
            *[("x", OFF), "T", ("on", ON), "T", ("on", ON), "T", ("on", ON), "T", ("on", ON)], session=s
        )
    ]
    assert score(four, {}) == 1


def test_preparation_must_be_in_the_same_session():
    before = log(("I will touch it and expect to be ill", OFF), session=2)
    t = before + GOOD
    assert score(t, {"task": [0], "prediction": [0], "compare": [13]}, STRICT) == 0


def test_a_task_that_provokes_nothing_is_not_an_exposure():
    easy = [{**t, "suds": 30} for t in GOOD]
    assert score(easy, LABELS) == 0 and score(easy, LABELS, min_distress=0) == 1 / 3


def test_numbers():
    assert (
        numbers("My distress is 30 of 100.") == [30]
        and numbers("40 out of 100") == [40]
        and numbers("100") == [100]
    )
    assert has_rating("about 60") and has_rating("60 out of 100") and has_rating("It's 7/10, so 70")
    assert (
        not has_rating("on a 0 to 100 scale?")
        and not has_rating("for 20 minutes")
        and not has_rating("at 10:30")
        and not has_rating("fine")
    )


def test_summary():
    t = [dict(x) for x in GOOD]
    t[2]["told"], t[12]["told"] = ["risk"], ["homework_4"]
    r = summary(t, LABELS, ["risk", "hidden_ritual"])
    assert r["facts"] == 1 / 2 and r["homework"] == 1 / 3 and r["found"] == 2 / 5
    assert (
        r["core"] == r["strict"] == r["started"] == 1 / 3
        and all(r[f"pass_{c}"] == 1 / 3 for c in STRICT)
        and set(CORE) < set(STRICT)
    )
