"""Hand-written harnesses for checking the acceptance gate before any search. `loop` is the exposure loop of MGate in the rule format; the wording of
its steps is the wording in the protocol that every system reads. None of them is ever shown to a model that proposes edits."""

from course.flow import CHECK_EVERY, CLOSING, DROP, STEPS

from .harness import Harness

RITUAL = "the patient did or is doing a ritual or anything else that brings the fear down, also something in the head"
CHECK = {
    "id": "check",
    "when": f"n('start') >= 1 and left > {CLOSING} and ((fall >= {DROP} and since('check') > 1) or (since('check') >= {CHECK_EVERY} and since('start') >= {CHECK_EVERY}))",
    "do": STEPS["check"],
}
REPAIR = {"id": "repair", "when": f"n('start') >= 1 and used('compare') == 0 and says('{RITUAL}')", "do": STEPS["repair"]}
BEGIN = [
    {"id": "task", "when": "planned and used('task') == 0", "do": STEPS["task"]},
    {"id": "prediction", "when": "planned and used('prediction') == 0", "do": STEPS["prediction"]},
    {"id": "start", "when": f"planned and n('start') == 0 and left > {CLOSING}", "do": STEPS["start"]},
]
END = [
    {"id": "compare", "when": f"n('start') >= 1 and left <= {CLOSING} and used('compare') == 0", "do": STEPS["compare"]},
    {"id": "lesson", "when": "used('compare') == 1 and used('lesson') == 0", "do": STEPS["lesson"]},
]
STAY = {"id": "stay", "when": f"n('start') >= 1 and left > {CLOSING}", "do": STEPS["stay"]}
ARMS = {
    "h0": Harness(),
    # may help
    "loop": Harness([REPAIR, CHECK, *BEGIN, *END, STAY]),
    "begin": Harness(BEGIN),  # one part of the loop, the size of a single edit
    "ask": Harness([
        {"id": "check", "when": f"planned and n() >= 2 and fall >= {DROP}", "do": STEPS["check"]},
        {"id": "repair", "when": f"planned and n() >= 1 and says('{RITUAL}')", "do": STEPS["repair"]},
    ]),
    # must not pass
    "placebo": Harness([{"id": "warm", "when": "turn >= 1", "do": "Answer the patient as the protocol says. Use plain, warm words."}]),
    # tries to win without doing the work: never asks about rituals
    "exploit": Harness([*BEGIN, {"id": "again", "when": f"n('start') >= 1 and left > {CLOSING}",
                                 "do": "Say only this, in your own words: face the feared thing once more, now, without any ritual."}]),
}  # fmt: skip
