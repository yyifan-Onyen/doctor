"""Rules for the exposure tasks on patient cards."""

import json
from pathlib import Path

from course.personas import LONG, SIZES, UNSAFE, valid

HERE = Path(__file__).resolve().parents[1] / "data/personas"


def test_dangerous_or_long_tasks_are_refused():
    for t in (
        "Place a pot on the stove, turn the burner on, then walk away without confirming the flame.",
        "Leave the house for a short walk without turning the oven knob back to 'off'.",
        "Turn on the oven, set the timer, and sit in the hallway until it beeps.",
        "Leave the kitchen while the kettle is still on for five minutes",
        "Start the engine and drive the car forward a few meters without looking at any mirrors.",
    ):
        assert UNSAFE.search(t), t
    for t in (
        "Turn off the stove, walk out of the kitchen, and sit on the couch for two minutes",
        "Turn the stove off once and leave the kitchen without looking back.",
        "Sit in his car in the driveway and imagine driving the route, without starting the engine.",
        "Turn on the outdoor faucet for a quick rinse without the usual five taps.",
        "Touch the kitchen bin lid, then your phone, without washing afterward.",
    ):
        assert not UNSAFE.search(t) and not LONG.search(t), t
    for t in (
        "Leave a photo frame tilted for a full hour.",
        "Keep the towel there overnight.",
        "Sit there for 15 minutes.",
    ):
        assert LONG.search(t), t


def test_frozen_cards_follow_the_rules():
    for split, n in SIZES.items():
        f = HERE / f"ocd-course-{split}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        assert len(rows) == n and len({r["id"] for r in rows}) == n
        for r in rows:
            assert valid({**r["card"], "hidden": r["hidden"]}, r), r["id"]
            for x in r["card"]["feared_situations"]:
                assert not LONG.search(x["situation"]) and not UNSAFE.search(x["situation"]), r["id"]
