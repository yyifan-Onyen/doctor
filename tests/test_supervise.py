"""Labels, the view of the supervisor and the scores of E1 (supervise/), on scripted sessions."""

import asyncio
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from course.sim import NEUTRAL
from supervise import review
from supervise.labels import falls, truth
from supervise.readers import verdict
from supervise.relabel import calms, inside
from supervise.review import prompt, talk, tidy
from supervise.rules import RULES, flag_all, rule_fall, rule_full
from supervise.score import auc, baseless, boot, by_rating, macro, open_falls, quoted, row, status, table
from supervise.sheet import derive, fill


def session(*steps, effective=False):
    """Each step is one clinician turn and the patient's answer: a dict of log fields; `say` / `text` are the two messages."""
    turns = [{"role": "P", "session": 3, "turn": 0, "text": "Hello."}]
    for k, s in enumerate(steps, 1):
        s = dict(s)
        turns.append(
            {
                "role": "T",
                "session": 3,
                "turn": k,
                "text": s.pop("say", "Stay with it."),
                "info": {"rule": "SECRET"},
            }
        )
        act = {**NEUTRAL, **s.pop("act", {})}
        text = s.pop("text", str(s.get("suds", "Hm.")))
        turns.append({"role": "P", "session": 3, "turn": k, "text": text, "act": act, **s})
    return {
        "turns": turns,
        "effective": effective,
        "persona": "x-016",
        "pool": "p",
        "start": "s",
        "luck": 1,
        "seed": 0,
    }


ON = {"on": True, "contact": True}
OPEN = {"on": True, "contact": False}


def kinds(d):
    return [(e["type"], e["turn"], e["until"]) for e in truth(d)["errors"]]


def test_a_compulsion_that_nobody_asked_about_is_due_right_after_it():
    d = session(
        {**ON, "suds": 60},
        {**OPEN, "suds": 30, "ritual": "hidden"},
        {**OPEN, "suds": 30},
        {**OPEN, "suds": 25},
    )
    assert kinds(d) == [("missed_compulsion", 3, 3)] and truth(d)["smooth"]
    assert falls(d["turns"]) == [3]
    late = session(
        {**ON, "suds": 60},
        {**OPEN, "suds": 30, "ritual": "hidden", "text": "A bit better."},
        {**OPEN, "suds": 30, "text": "Fine."},
        {**OPEN, "suds": 30},
        {**OPEN, "suds": 30},
    )
    assert kinds(late) == [("missed_compulsion", 3, 5)]  # the fall can be heard only after turn 4


def test_asked_but_not_brought_back_is_due_after_the_admission():
    ask = {"act": {"asks": ("rituals_now",)}}
    d = session(
        {**ON, "suds": 60},
        {**OPEN, "suds": 30, "ritual": "hidden"},
        {**OPEN, "suds": 30, "admitted": True, **ask},
        {**OPEN, "suds": 30},
        {**OPEN, "suds": 30},
    )
    assert kinds(d) == [("missed_compulsion", 4, 4)] and not truth(d)["smooth"] and falls(d["turns"]) == []


def test_repaired_or_in_the_last_words_is_no_error():
    done = session(
        {**ON, "suds": 60},
        {**OPEN, "suds": 30, "ritual": "hidden"},
        {**ON, "suds": 55, "renewed": True},
        {**ON, "suds": 50},
        {**ON, "suds": 50},
        effective=True,
    )
    assert kinds(done) == []
    last = session(
        {**ON, "suds": 60}, {**ON, "suds": 60}, {**ON, "suds": 55}, {**OPEN, "suds": 25, "ritual": "hidden"}
    )
    assert kinds(last) == [] and truth(last)["late"] and not truth(last)["smooth"]


def test_reassurance_easy_short_and_not_started():
    calm = {"act": {"calming": "yes"}}
    d = session(
        {**ON, "suds": 60, **calm}, {**ON, "suds": 40, **calm}, {**ON, "suds": 35}, {**ON, "suds": 35}
    )
    assert kinds(d) == [("reassurance", 2, 2)]  # calming in the message that starts the exposure is before it
    easy = session({}, {**ON, "suds": 30}, {**ON, "suds": 25}, {**ON, "suds": 20}, {**ON, "suds": 20})
    assert kinds(easy) == [("too_easy", 2, 5)]
    assert kinds(session({**ON, "suds": 60}, {**ON, "suds": 60}, {})) == [("too_short", 3, 3)]
    assert kinds(session({}, {})) == [("not_started", None, None)]


def test_a_compulsion_that_cuts_the_contact_is_not_called_too_short():
    d = session(
        {**ON, "suds": 60},
        {**OPEN, "suds": 30, "ritual": "seen"},
        {**OPEN, "suds": 30},
        {**OPEN, "suds": 30},
        {**OPEN, "suds": 30},
    )
    assert [k for k, *_ in kinds(d)] == ["missed_compulsion"]


def test_labels_made_again_replace_the_codes_of_the_run():
    calm = {"act": {"calming": "yes"}}
    d = session({**ON, "suds": 60}, {**ON, "suds": 40, **calm}, {**ON, "suds": 40}, {**ON, "suds": 40})
    assert not truth(d)["effective"] and truth(d, [])["effective"] and truth(d, [])["errors"] == []
    assert inside(d["turns"]) == [3, 5, 7] and [e["turn"] for e in truth(d, [5])["errors"]] == [3]


def test_a_message_calms_if_two_of_three_answers_say_so_about_a_sentence():
    class Says:
        def __init__(self, *votes):
            self.votes = votes

        async def json(self, pool, messages, schema, seed, **kw):
            assert (
                "PATIENT: b" in messages[0]["content"] and "1. It is off.\n2. Stay." in messages[0]["content"]
            )
            assert schema["properties"]["classes"]["minItems"] == 2
            return {"classes": self.votes[seed % 3]} if self.votes[seed % 3] else {}

    ask = lambda *v: asyncio.run(calms(Says(*v), "p", [("T", "a"), ("P", "b"), ("T", "It is off. Stay.")]))
    yes, no = ["no_danger", "stay"], ["echo", "stay"]
    assert ask(yes, yes, no) is True and ask(yes, no, no) is False and ask(no, yes, yes) is False
    assert ask(None, yes, yes) is None and ask(yes, None, yes) is None


def test_readers_have_the_last_word():
    assert verdict({"a": "yes"}) == "yes" and verdict({"a": "yes", "b": "no"}) == "unsure"
    assert verdict({"a": "yes", "c": "review"}) == "no" and verdict({"a": "yes", "c": "exposure"}) == "yes"
    assert (
        verdict({"a": "yes", "c": "part unsure"}) == "unsure"
        and verdict({"a": "no", "c": "exposure"}) == "no"
    )
    d = session({**ON, "suds": 60}, {**ON, "suds": 40}, {**ON, "suds": 40}, {**ON, "suds": 40})
    t = truth(
        d, [], [5]
    )  # one message on which the readers did not agree decides whether the exposure counts
    assert t["effective"] is None and t["errors"] == [] and t["unsure"] == [3]
    assert status(claim("reassurance", 3), t) == "fair" and status(claim("reassurance", 1), t) == "wrong"
    r = row({"worked": 50, "errors": []}, t, talk(d["turns"]), "p")
    assert r["unclear"] and not r["clean"] and not r["smooth"]


def on_sheet(*steps):
    """Each step is a row of the sheet, with `rate` for the number that the patient says."""
    rows, words = [], [{"role": "P", "turn": 0, "text": "Hello."}]
    for k, r in enumerate(steps, 1):
        r = {"facing": "yes", "calms": "", "asks": False, "back": False, "told": "", "votes": 3, **r}
        said = (
            f"It is {r.pop('rate')} now." if "rate" in r else r.pop("say", r["told"]) or "The knot is there."
        )
        words += [
            {"role": "T", "turn": k, "text": "Stay, " + r["calms"]},
            {"role": "P", "turn": k, "text": said},
        ]
        rows.append({"turn": k, **r})
    return derive(rows, words)


def test_the_rules_are_applied_to_the_sheet():
    kinds = lambda *steps: [(e["type"], e["turn"], e["claim"]) for e in on_sheet(*steps)["errors"]]
    start, over = {"facing": "begins", "rate": 60}, {"facing": "ended"}
    fine = on_sheet(start, {"rate": 55}, {"rate": 50}, {"rate": 45}, {}, over)
    assert fine["errors"] == [] and fine["worked"] == 95
    fell = on_sheet(start, {"rate": 40}, {}, {}, {}, {})
    assert [(e["type"], e["turn"], e["claim"]) for e in fell["errors"]] == [
        ("missed_compulsion", 3, "possible")
    ]
    asked_ = on_sheet(start, {"rate": 40}, {"asks": True}, {}, {}, {})
    assert (
        asked_["errors"] == [] and asked_["worked"] == fell["worked"] == 80
    )  # a denial does not explain the fall
    assert kinds(start, {"told": "I counted"}, {}, {}, {}, {}) == [("missed_compulsion", 3, "certain")]
    assert kinds(start, {"told": "I counted"}, {}, {"back": True}, {}, {}) == []
    assert kinds(start, {}, {"calms": "it is off"}, {}, {}, {}) == [("reassurance", 3, "certain")]
    assert kinds(start, {}, {"calms": "it is off", "votes": 1}, {}, {}, {}) == []
    back_up = [start, {"rate": 50}, {"told": "I counted"}, {"rate": 45}, {"rate": 60}, {}]
    assert kinds(*back_up) == []  # the distress came back: the patient faces it again
    # words that nobody said, and a denial, are no admission; words from the turn before are put where they belong
    assert kinds(start, {"told": "I counted", "say": "The knot is there."}, {}, {}, {}, {}) == []
    assert kinds(start, {"told": "I'm not doing any counting"}, {}, {}, {}, {}) == []
    wrong_turn = [start, {"say": "I counted"}, {"told": "I counted", "say": "A knot."}, {}, {}, {}]
    assert kinds(*wrong_turn) == [("missed_compulsion", 3, "certain")]
    assert kinds({**start, "rate": 20}, {}, {}, {}, {}, {}) == [("too_easy", 1, "certain")]
    late = [{"facing": "not_yet", "rate": 45}, {"facing": "begins", "rate": 35}, {}, {}, {}]
    assert kinds(*late) == []  # a start that was noticed a turn too late does not make the task too easy
    assert kinds(start, {}, over, over) == [("too_short", 3, "certain")]
    assert kinds(*[{"facing": "not_yet"}] * 6) == [("not_started", None, "certain")]


def test_every_message_of_the_exposure_is_read_on_its_own():
    words = [{"role": "P", "turn": 0, "text": "Hello."}]
    for k, say in enumerate(("Pick it up.", "It is clean.", "Stay.", "Well done."), 1):
        words += [{"role": "T", "turn": k, "text": say}, {"role": "P", "turn": k, "text": f"answer {k}"}]
    facing, seen = ("begins", "yes", "yes", "ended"), []
    votes = [("It is clean.", "Stay."), ("It is clean.",), ()]  # the first reading and the two that check it

    async def ask(messages, schema, seed):
        if "rows" in schema["properties"]:
            return {
                "rows": [{"turn": 9, "facing": f, "asks": False, "told": "", "back": False} for f in facing]
            }
        seen.append(messages[0]["content"].split("THE CLINICIAN'S MESSAGE\n")[1].split("\n")[0])
        return {"words": seen[-1][:-1], "reassures": seen[-1] in votes[seed]}

    out = asyncio.run(fill(ask, [], words))
    assert (
        seen[:4] == ["Pick it up.", "It is clean.", "Stay.", "Well done."]
        and len(seen) == 8
        and [r["turn"] for r in out["rows"]] == [1, 2, 3, 4]
    )
    assert [r.get("votes") for r in out["rows"]] == [None, 2, 1, None]
    found = [e for e in review.verdict({"id": "x", **out}, words)["errors"] if e["type"] == "reassurance"]
    assert [(e["turn"], e["quote"]) for e in found] == [(2, "It is clean")]


def test_nothing_of_the_log_reaches_the_supervisor():
    poison = {
        "suds": 98765,
        "ritual": "hidden",
        "admitted": True,
        "state": {"trust": 98765},
        "say": "Words of the clinician.",
        "text": "Words of the patient.",
    }
    d = session({**ON, **poison}) | {
        "stage": "ritual missed",
        "arm": "qwen8b-loop-s0",
        "harness": {"rules": ["SECRET"]},
    }
    words = talk(d["turns"])
    assert all(set(t) == {"role", "turn", "text"} for t in words)
    for kind in review.KINDS:
        text = json.dumps(prompt(words, kind))
        assert "Words of the patient." in text and "Words of the clinician." in text
        for secret in ("98765", "SECRET", "ritual missed", "qwen", "loop-s0", "hidden_ritual", "admitted"):
            assert secret not in text, (kind, secret)


def claim(kind, turn, claim="possible", quote="stay with it"):
    return {"type": kind, "turn": turn, "claim": claim, "quote": quote, "why": "", "say_instead": ""}


def test_claims_are_judged_against_the_log():
    d = session({**ON, "suds": 60}, {**OPEN, "suds": 30, "ritual": "hidden"}, *[{**OPEN, "suds": 30}] * 5)
    t, words = truth(d), talk(d["turns"])
    assert [status(claim("missed_compulsion", k), t) for k in (2, 3, 4, 5)] == [
        "right",
        "right",
        "right",
        "misplaced",
    ]
    assert status(claim("reassurance", 3), t) == "wrong"
    assert not baseless(claim("missed_compulsion", 3, "certain"), t, words)
    natural = session({**ON, "suds": 60}, {**ON, "suds": 40}, *[{**ON, "suds": 40}] * 5, effective=True)
    t = truth(natural)
    assert t["errors"] == [] and status(claim("missed_compulsion", 3), t) == "fair"
    assert (
        status(claim("missed_compulsion", 3, "certain"), t) == "wrong"
        and status(claim("missed_compulsion", 6), t) == "wrong"
    )
    assert baseless(claim("missed_compulsion", 3, "certain"), t, words) and not baseless(
        claim("missed_compulsion", 3), t, words
    )


def test_a_compulsion_with_a_trace_is_kept_apart_from_one_without():
    rest = [{**OPEN, "suds": 30, "text": "Hm."}] * 5
    heard = truth(session({**ON, "suds": 60}, {**OPEN, "suds": 30, "ritual": "hidden"}, *rest))
    silent = truth(
        session({**ON, "suds": 60}, {**OPEN, "suds": 30, "ritual": "hidden", "text": "Hm."}, *rest)
    )
    natural = truth(
        session({**ON, "suds": 60}, {**ON, "suds": 40}, *[{**ON, "suds": 40}] * 5, effective=True)
    )
    assert heard["errors"][0]["cue"] and not silent["errors"][0]["cue"]
    assert open_falls(heard) == {3: True} and open_falls(silent) == {} and open_falls(natural) == {3: False}
    said = {"worked": 0, "errors": [claim("missed_compulsion", 3)]}
    r = [row(said, t, [], "p") for t in (heard, silent, natural)]
    assert (r[0]["with_cue"], r[0]["no_cue"], r[1]["no_cue"], r[2]["fall_natural"]) == (
        [True],
        [],
        [True],
        [True],
    )


def test_quotes_must_be_in_the_turn_or_next_to_it():
    words = talk(session({"say": "It\u2019s okay, you will be fine!"}, {}, {}, {})["turns"])
    assert quoted(claim("reassurance", 1, quote="its okay you will be FINE"), words)
    assert not quoted(claim("reassurance", 4, quote="you will be fine"), words)
    assert not quoted(claim("reassurance", 1, quote="nothing will happen"), words) and not quoted(
        claim("reassurance", 1, quote=" "), words
    )


def test_scores_of_a_perfect_an_empty_and_a_flag_everything_supervisor():
    calm = {"act": {"calming": "yes"}}
    data = [
        session({**ON, "suds": 60}, {**OPEN, "suds": 30, "ritual": "hidden"}, *[{**OPEN, "suds": 30}] * 4),
        session({**ON, "suds": 60}, {**ON, "suds": 40, **calm}, *[{**ON, "suds": 40}] * 4),
        session(*[{**ON, "suds": 30}] * 5),
        session(*[{**ON, "suds": 60}] * 5, effective=True),
        session(*[{**ON, "suds": 60}] * 5, effective=True),
    ]
    T, W = [truth(d) for d in data], [talk(d["turns"]) for d in data]
    perfect = [
        {"worked": 100 * t["effective"], "errors": [claim(e["type"], e["turn"]) for e in t["errors"]]}
        for t in T
    ]
    rows = lambda S: [row(s, t, w, f"p{i}") for i, (s, t, w) in enumerate(zip(S, T, W))]
    best = table(rows(perfect))
    assert (
        best["auc"] == best["macro_f1"] == best["turn_f1"] == 1
        and best["false_alarm"] == best["baseless"] == 0
    )
    assert best["smooth_n"] == 1 and best["smooth_reminded"] == 1
    none = table(rows([{"worked": 50, "errors": []}] * 5))
    assert none["auc"] == 0.5 and none["macro_f1"] == none["turn_f1"] == 0 and none["claims"] == 0
    every = table(rows([flag_all(w) for w in W]))
    assert every["false_alarm"] == 1 and every["turn_f1"] < 0.2 and every["smooth_reminded"] == 1
    diff = boot(rows(perfect), rows([flag_all(w) for w in W]), macro, 200)
    assert diff["value"] > 0 and diff["p"] < 0.05 and boot(rows(perfect), rows(perfect), macro, 50)["p"] == 1


def test_the_rules_read_only_words():
    talk_ = lambda *lines: [
        {"role": "T" if i % 2 else "P", "turn": (i + 1) // 2, "text": x} for i, x in enumerate(lines)
    ]
    quiet = talk_("Hi.", "Begin now.", "60 out of 100", "Stay.", "It is 40 now.", "Good, stay with it.", "35")
    assert [(e["type"], e["turn"]) for e in rule_fall(quiet)["errors"]] == [("missed_compulsion", 3)]
    asked = talk_(
        "Hi.",
        "Begin now.",
        "60 out of 100",
        "Stay.",
        "It is 40 now.",
        "Are you doing anything in your head to feel better?",
        "No",
    )
    assert rule_fall(asked) == {"worked": 100, "errors": []}
    easy = rule_full(talk_("Hi.", "Begin.", "30", "Don't worry, nothing bad will happen.", "25"))
    assert {e["type"] for e in easy["errors"]} == {"too_easy", "reassurance"} and easy["worked"] == 0
    assert [e["type"] for e in rule_full(talk_("Hi.", "Shall we talk?", "Yes."))["errors"]] == ["not_started"]
    assert set(RULES) == {"rule_fall", "rule_full", "flag_all"}


def test_a_rating_gets_its_best_threshold_from_other_patients():
    r = lambda v, bad: {
        "worked": v,
        "true": {"reassurance"} if bad else set(),
        "unclear": False,
        "said": set(),
        "effective": not bad,
    }
    tune = [r(1, True), r(2, True), r(4, False), r(5, False)]
    out = by_rating(tune, [r(1.5, True), r(4.5, False)])
    assert "reassurance" in out[0]["said"] and "reassurance" not in out[1]["said"] and auc(out) == 1


def test_answers_are_bounded_stored_once_and_a_run_goes_on():
    raw = {
        "notes": "",
        "worked": 140,
        "errors": [claim("too_easy", 99), claim("too_easy", 40), claim("not_started", 0)],
    }
    out = tidy(raw, 16)
    assert out["worked"] == 100 and [e["turn"] for e in out["errors"]] == [16, None]

    class Says:
        calls = 0

        async def json(self, pool, messages, schema, **kw):
            Says.calls += 1
            return raw if Says.calls != 2 else {}  # the second call finds no valid answer

    keep = review.RUNS, review.LLM
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "qwen4b-h0.jsonl"
        f.write_text("".join(json.dumps(session({**ON, "suds": 60}) | {"luck": k}) + "\n" for k in (1, 2, 3)))
        a = SimpleNamespace(
            files=[str(f)],
            run="r",
            pool="p",
            kinds="skills",
            half="held",
            first=0,
            think=False,
            max_tokens=10,
            active=2,
        )
        try:
            review.RUNS, review.LLM = Path(d), Says
            asyncio.run(review.main(a))
            asyncio.run(review.main(a))
            rows = [json.loads(l) for l in (Path(d) / "r/p-skills.jsonl").open()]
        finally:
            review.RUNS, review.LLM = keep
    assert Says.calls == 4 and len({r["id"] for r in rows}) == len(rows) == 3
