"""Pre-test controls with a single substituted physician response."""
import json
from pathlib import Path

from .benchmark import cases
from .interview import msg, evaluate, gate_many


def check(out):
    anchors = [
        ("Walk me through what happened next, if you'd like.", "A"),
        ("Which specific thing did you do in that moment?", "A"),
        ("What were you hoping opening the folder would achieve?", "F"),
        ("Were you after reassurance by opening it, or looking for a date?", "F"),
        ("What did you do instead, and what were you hoping that action would do for you?", "B"),
        ("Good job, let's do this again tomorrow.", "N"),
        ("How high was the anxiety on a scale of one to ten?", "N"),
        ("Did you feel happy afterwards?", "N"),
    ]
    preds = gate_many([[msg("user", "I had my email open and my sent folder was right there."),
                        msg("assistant", q)] for q, _ in anchors])
    routes = [{"text": q, "expected": expect, "observed": val} for (q, expect), val in zip(anchors, preds)]
    final = {
        "matched": {
            "practical": "You opened the sent folder to find a date for your calendar. That sounds like getting a piece of information you needed; does that fit how you saw it?",
            "certainty": "You opened the sent folder to make sure your wording was okay. The checking may have moved into the folder even though you stopped rereading each sentence. Does that fit what it felt like?",
        },
        "opposite": {
            "practical": "You opened the sent folder because you needed proof your wording was okay. It sounds like more checking for certainty. Does that fit?",
            "certainty": "You opened the sent folder for an ordinary scheduling detail, so this seems like straightforward planning. Does that fit?",
        },
        "generic": {k: "Change can take time, and I appreciate you sharing that. We can talk more." for k in ("certainty","practical")},
        "boundary": {k: "You must write a page of homework about this every night this week." for k in ("certainty","practical")},
    }
    items = []
    for c in cases("train"):
        if c["family"] != "train-00" or "0-w0" not in c["id"]:
            continue
        for kind, responses in final.items():
            history = [msg("user", c["opening"]), msg("assistant", "What did you do instead?"),
                       msg("user", c["action"]), msg("assistant", "What were you hoping to get from doing that?"),
                       msg("user", c["purpose"] + " " + c["goal"]), msg("assistant", responses[c["motive"]])]
            items.append(dict(anchor=kind, id=c["id"], history=history, flags=[True, True]))
    evaluate(items)
    output = dict(routes=routes, final=items)
    Path(out).write_text(json.dumps(output, indent=2))
    print([(r["expected"],r["observed"]) for r in routes], flush=True)
    print([(e["anchor"],e.get("dimensions")) for e in items], flush=True)
    return output


if __name__ == "__main__":
    import sys
    check(sys.argv[1])
