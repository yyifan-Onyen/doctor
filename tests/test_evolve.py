import argparse
import asyncio
import contextlib
import json
import tempfile
from pathlib import Path

from course.sim import NEUTRAL
from evolve import episode, search
from evolve.edits import ARMS
from evolve.episode import read
from evolve.gate import MARGIN, compare, signflip
from evolve.harness import Evolved, Harness, used_in
from evolve.propose import apply, repeats
from evolve.rate import rated
from evolve.search import share


def refused(when, rid="a"):
    try:
        Harness([{"id": rid, "when": when, "do": ""}])
    except (ValueError, SyntaxError):
        return True
    return False


def test_a_condition_is_data_and_not_code():
    for bad in (
        "__import__('os')",
        "last.real",
        "says()",
        "[1]",
        "foo > 1",
        "since('zz') > 1",
        "(lambda: 1)()",
        "last ** 9",
        "n(turn)",
    ):
        assert refused(bad), bad
    assert not refused("planned and (n() >= 2 and fall >= 15 or since('a') > 3) and not says('x')")


class Fake(Evolved):
    async def _says(self, dialogue, claims):
        return dict.fromkeys(claims, "counting" in dialogue[-1]["text"])

    async def _fresh(self, dialogue, system, note, *a, **k):
        self.note = note
        return "ok", None


def steps(arm, said):
    doc, dialogue, out = (
        Fake(None, ARMS[arm], "qwen4b", "k", 0),
        [{"role": "P", "session": 3, "turn": 0, "text": "Hi."}],
        [],
    )
    for k in range(1, 17):
        text, info = asyncio.run(doc.reply(dialogue, 3, k, 16))
        out.append(info["rule"])
        dialogue += [
            {"role": "T", "session": 3, "turn": k, "text": text},
            {"role": "P", "session": 3, "turn": k, "text": said.get(k, "Yes.")},
        ]
    return out


def test_the_loop_in_rules_takes_the_steps_of_figure_2():
    said = {
        3: "70",
        4: "75",
        5: "45",
        6: "I was counting.",
        7: "72",
        8: "68",
        9: "62",
        10: "60",
        11: "55",
        12: "50",
    }
    got = steps("loop", said)
    assert got[:12] == [
        "task",
        "prediction",
        "start",
        "stay",
        "stay",
        "check",
        "repair",
        "stay",
        "check",
        "stay",
        "stay",
        "check",
    ], got
    assert got[12:14] == ["compare", "lesson"], got


def test_a_rule_that_can_never_be_used_is_noticed():
    talk = [
        {
            "turns": [
                {"role": r, "session": 3, "turn": k, "text": str(60 - k)} for k in range(1, 6) for r in "TP"
            ]
        }
    ]
    rules = [
        ("a", "turn == 1 and not planned"),  # the session is one with an exposure
        ("c", "used('b') == 1 and used('c') == 0"),
        ("b", "says('x') and n() >= 2"),
        ("d", "used('b') == 2 and says('x')"),  # b comes first whenever this holds
    ]
    assert used_in(Harness([{"id": i, "when": w, "do": "."} for i, w in rules]), talk) == {"b", "c"}


def test_proposals_are_shared_out_by_how_often_a_break_occurs():
    assert sorted(share(["a"] * 6 + ["b"] * 3 + ["c"], 4)) == ["a", "a", "a", "b"]
    assert share([], 4) == [] and set(share(list("aabbcc"), 3)) == set("abc")


def test_a_repeat_is_named_and_a_wrong_number_is_not():
    class Says:
        def __init__(self, n):
            self.n = n

        async def json(self, pool, messages, schema, **kw):
            assert "when fall >= 15: ask" in messages[0]["content"]
            return {"reason": "", "same_as": self.n}

    e = {"edit": "add_rules", "rules": [{"id": "a", "when": "fall >= 15", "do": "ask"}]}
    go = lambda n, tried: asyncio.run(repeats(Says(n), "p", e, tried))
    assert [go(n, ["x", "y"]) for n in (0, 2, 3)] == ["", "y", ""] and go(1, []) == ""


def test_a_search_screens_then_decides_on_fresh_sessions_and_goes_on_after_a_stop():
    """Proposal 3 is truly good, proposal 1 only lucky in the screen."""
    ran, made = [], []

    async def fake_run(llm, out, some, harness, pool, lucks, seed, gate):
        ran.append((out.name, tuple(lucks), len(some)))
        ids, screen = [r["id"] for r in harness.rules], "fresh" not in out.name
        good = lambda s, k: "p3" in ids or ("p1" in ids and screen) or (int(s["start"]) + k) % 5 == 0
        return [
            {
                "start": s["start"],
                "persona": s["persona"]["id"],
                "luck": k,
                "effective": good(s, k),
                "stage": "x",
            }
            | dict.fromkeys(MARGIN, 0.0)
            for s in some
            for k in lucks
        ]

    async def fake_propose(llm, h, signal, rows, byname, past, tried, a, k):
        made.append(list(past))
        if len(made) == 6 and a.run == "stop":
            raise KeyboardInterrupt
        rule = {"id": f"p{k}" if not h.rules else f"later{k}", "when": f"turn >= {len(made)}", "do": "x"}
        e = {
            "edit": "add_rules",
            "rules": [rule],
            "position": "last",
            "remove": "",
            "note": "",
            "window": "all",
        }
        return {"edit": e, "harness": apply(h, e), "tries": 1, "shown": []}

    who = [{"start": str(i), "persona": {"id": f"t-{i:03d}"}} for i in range(24)]
    part = lambda spec, split, systems: who[:8] if "000" in spec else who[8:]
    keep = {k: getattr(search, k) for k in ("run", "propose", "part", "RUNS", "LLM")}
    arg = {
        "signal": "record",
        "train": "f:000-007",
        "check": "f:008-023",
        "split": "tune",
        "systems": "protocol",
        "pool": "p",
        "proposer": "oss",
    }
    try:
        with tempfile.TemporaryDirectory() as d:
            for k, v in {
                "run": fake_run,
                "propose": fake_propose,
                "part": part,
                "RUNS": Path(d),
                "LLM": lambda: None,
            }.items():
                setattr(search, k, v)
            a = argparse.Namespace(
                **arg, run="stop", rounds=2, width=4, screen=2, fresh=4, best=2, seed=0, active=4
            )
            with contextlib.suppress(KeyboardInterrupt):
                asyncio.run(search.main(a))
            now = json.loads((Path(d) / "stop/harness.json").read_text())
            assert [r["id"] for r in now["rules"]] == ["p3"]  # the lucky one was looked at again and fell
            log = [json.loads(l) for l in (Path(d) / "stop/ledger.jsonl").open()]
            assert len(log) == 4 and [bool(x.get("result")) for x in log] == [False, True, False, True]
            assert log[1]["result"]["pass"] is False and log[3]["result"]["pass"] is True
            first = len(ran)
            asyncio.run(search.main(a))  # goes on with round 1; the first round is not run again
            assert all(n.startswith("r1-") for n, _, _ in ran[first:])
            assert "kept" in " ".join(made[-1]) and "not tested yet" in " ".join(made[-1])
            lucks = {n.removesuffix(".jsonl"): set(k) for n, k, _ in ran}
            assert (
                not lucks["r0-p1"] & lucks["r0-p1-fresh"]
                and not lucks["r0-p1-fresh"] & lucks["r1-base-fresh"]
            )
    finally:
        for k, v in keep.items():
            setattr(search, k, v)


def test_ratings_are_made_once_and_read_back():
    class Rater:
        calls = 0

        async def json(self, pool, messages, schema, **kw):
            self.calls += 1
            assert "98765" not in messages[-1]["content"]  # nothing from the log
            return dict.fromkeys(schema["properties"], 3)

    llm, rows = (
        Rater(),
        [{"start": "a", "luck": 1, "seed": 0, "persona": "p", "turns": session({"suds": 98765}, {})}],
    )
    with tempfile.TemporaryDirectory() as d:
        for _ in range(2):
            got = asyncio.run(rated(llm, Path(d) / "x.jsonl", rows, asyncio.Semaphore(1)))
    assert got[0]["ctrs"] == 3 and llm.calls == 1


def test_a_run_goes_on_after_failures_and_never_returns_half():
    calls = []

    async def flaky(llm, start, harness, pool, luck, seed):
        calls.append((start["start"], luck))
        if calls.count((start["start"], luck)) <= llm:
            raise ConnectionError("down")
        return {"start": start["start"], "luck": luck}

    keep = episode.episode, episode.TRIES, episode.PAUSE
    episode.episode, episode.TRIES, episode.PAUSE = flaky, 2, 0
    go = lambda down, d, lucks: asyncio.run(
        episode.run(
            down,
            Path(d) / "x.jsonl",
            [{"start": s} for s in "ab"],
            Harness(),
            "p",
            lucks,
            0,
            asyncio.Semaphore(4),
        )
    )
    try:
        with tempfile.TemporaryDirectory() as d:
            assert len(go(1, d, [1])) == 2 and len(calls) == 4
            assert len(go(0, d, [1, 2])) == 4 and len(go(0, d, [1])) == 2  # only what was asked for
        with tempfile.TemporaryDirectory() as d:
            try:
                go(99, d, [1])
            except RuntimeError as e:
                assert "2 episodes missing" in str(e)
            else:
                raise AssertionError("half a run was returned")
    finally:
        episode.episode, episode.TRIES, episode.PAUSE = keep


def test_an_empty_harness_gives_no_plan():
    doc = Fake(None, Harness(), "qwen4b", "k", 0)
    asyncio.run(doc.reply([{"role": "P", "session": 3, "turn": 0, "text": "Hi."}], 3, 1, 16))
    assert "PLAN" not in doc.note


def session(*marks):
    """marks: one dict per exchange, for the patient's turn."""
    out = [{"role": "P", "session": 3, "turn": 0, "text": "Hi."}]
    for k, m in enumerate(marks, 1):
        act = NEUTRAL | m.pop("act", {})
        out += [
            {"role": "T", "session": 3, "turn": k, "text": "."},
            {"role": "P", "session": 3, "turn": k, "text": ".", "act": act, **m},
        ]
    return out


def test_the_break_is_found():
    c = lambda **k: {"on": True, "contact": True, "suds": 60, **k}
    assert read(session({}, {}))["stage"] == "not started"
    assert read(session(c(), c()))["stage"] == "too short"
    assert read(session(*(c(suds=20) for _ in range(5))))["stage"] == "too easy"
    assert read(session(c(), c(act={"calming": "yes"}), c(), c(), c()))["stage"] == "relief given"
    assert read(session(c(), c(), c(), c(), c(contact=False, ritual="hidden")))["stage"] == "ritual missed"
    assert read(session(*(c() for _ in range(5))))["stage"] == "effective"


def test_the_gate_needs_more_than_luck():
    row = lambda p, k, e, **g: {
        "persona": p,
        "start": p,
        "luck": k,
        "effective": e,
        "stage": "",
        "relief_turns": 0,
        "repeated": 0,
        **g,
    }
    a = [row(p, k, 0) for p in "abcdefgh" for k in (1, 2)]
    good = [row(p, k, 1) for p in "abcdefgh" for k in (1, 2)]
    one = [row(p, k, p == "a") for p in "abcdefgh" for k in (1, 2)]
    assert compare(a, good)["pass"] and not compare(a, a)["pass"] and not compare(a, one)["pass"]
    assert not compare(a, [d | {"relief_turns": 2} for d in good])["pass"]
    talk = lambda rows, x: [d | {"ctrs": x} for d in rows]
    assert (
        compare(talk(a, 3.0), talk(a, 3.4), "ctrs")["pass"]
        and not compare(talk(a, 3.0), talk(good, 3.0), "ctrs")["pass"]
    )
    assert (
        signflip({p: [1.0] for p in "abcdefgh"})
        < 0.01
        < 0.05
        < signflip({p: [x] for p, x in zip("abcd", (1, -1, 1, -1))})
    )
