"""Frozen random audit of original test sources. Independent of trajectories."""

import argparse
from collections import Counter, defaultdict

from .human import ROOT, load
from .reading_packets import distribute, intake, sample, validate_interval

FULL = "interview-test-sources"
BASE = "3404d994bd335a134c29587df22a99fb493d69ff6539e77d9018d229e8b686b9"
LABEL = "interview-random"
ENDPOINT = "Any of four action or four referent judgments differs from the generator."


def frame(links):
    test = load("test")
    assert len(test) == 4096 and len(links) == 12288
    units = defaultdict(list)
    seen = set()
    for r in links:
        key = (r["index"], r["task"])
        assert 0 <= r["index"] < len(test) and key not in seen
        seen.add(key)
        source = test[r["index"]]["source"]
        cat = r["task"]
        assert ("expected" in r) == (cat != "plausible")
        units[source].append(dict(
            qid=r["qid"], category=cat, gold=r.get("expected"),
            index=r["index"], primary=cat in ("read", "action"),
        ))
    assert len(units) == 1024
    assert all(
        Counter(z["category"] for z in rows) == {"action": 4, "read": 4, "plausible": 4}
        for rows in units.values()
    )
    return units


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("sample", "intake", "full", "answers"))
    mode = ap.parse_args().mode
    if mode in ("full", "answers"):
        distribute(ROOT, FULL if mode == "full" else "interview-test-answers")
        return
    validate_interval()
    plan = sample(ROOT, FULL, BASE, LABEL, frame, 128, 271828, ENDPOINT)
    if mode == "intake":
        intake(ROOT, LABEL, plan)


if __name__ == "__main__":
    run()
