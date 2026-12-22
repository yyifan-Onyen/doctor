"""Decision-supervision variant of the last Doctor RSI round (GOAL 3.5, ablation 4.2b).

Starts from the same parent theta_{R-1} and uses exactly the interviews selected for the ordinary last
round. A pair qualifies when both twins were selected (both 10/10). Within each activity half of the
qualifying pairs, chosen by a fixed hash, replace their English reply target with the collector's own
correct structured choice (the form is appended to the last patient turn); every other example and the
number of updates are unchanged.

Run with the main Doctor RSI run's DRSI_RUN after its training has finished:
    python -m drsi.grounded.decision fit|test
"""
import argparse
from collections import defaultdict
import os
from .benchmark import LETTERS, STATES, form, seed
from .study import (CHECKPOINT, DATA, OUT, ROUNDS, SEEDS, calibrate, evaluate, filehash, freeze, immutable,
                    model_name, pool_name, read, round_cases, train, trainer_slots)
from ..launch import workers


def dataset(rep):
    last = (rep, ROUNDS - 1, "on")
    original = read(DATA / f"{pool_name(last)}.json")
    source = {c["id"]: c for c in round_cases(ROUNDS - 1)}
    pairs = defaultdict(list)
    for e in original:
        pairs[source[e["id"]]["pair"]].append(e)
    eligible = defaultdict(list)
    for pair, eps in pairs.items():
        if len(eps) == 2 and all(e["decision_score"] == 10 for e in eps):
            eligible[source[eps[0]["id"]]["family"]].append(pair)
    use = {p for group in eligible.values() for p in sorted(group, key=lambda p: seed("decision", p))[:len(group) // 2]}
    revised = []
    for e in original:
        c = source[e["id"]]
        if c["pair"] in use:
            if list(e["decision"]) != c["truth"] or not {2 * c["target"], 2 * c["target"] + 1} <= set(e["questions"]):
                raise ValueError("No verified source decision")
            letter = LETTERS[c["forms"].index(STATES.index(tuple(e["decision"])))]
            h = e["history"][:-1] + [dict(e["history"][-1], content=e["history"][-1]["content"] + "\n" + form(c))]
            e = dict(e, history=h, reply=letter, valid=True, target_type="decision")
        else:
            e = dict(e, target_type="reply")
        revised.append(e)
    dest = DATA / f"s{rep}-r{ROUNDS - 1}-decision.json"
    immutable(dest, revised)
    immutable(OUT / "decision-training" / f"{rep}.json",
              dict(rows=len(revised), eligible_pairs=sum(map(len, eligible.values())), decision_rows=2 * len(use),
                   source=filehash(DATA / f"{pool_name(last)}.json"), selected=filehash(dest)))
    return dest


def name(rep):
    return f"s{rep}-decision-r{ROUNDS}"


def fit():
    from concurrent.futures import ThreadPoolExecutor
    slots = trainer_slots()
    jobs = {}
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        for i, rep in enumerate(SEEDS):
            parent = read(CHECKPOINT / f"{model_name((rep, ROUNDS - 2, 'on'))}.json")["adapter"]
            jobs[rep] = pool.submit(train, (rep, ROUNDS - 1, "decision"), dataset(rep), parent, slots[i % len(slots)])
            if len(jobs) % len(slots) == 0:
                for f in jobs.values():
                    f.result()
        adapters = {rep: f.result() for rep, f in jobs.items()}
    return adapters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test", "all"))
    args = parser.parse_args()
    if ROUNDS < 2:
        raise ValueError("Needs at least two rounds")
    freeze()
    os.environ["DRSI_WORKER_MODULE"] = "drsi.grounded.worker"
    if args.stage in ("fit", "all"):
        adapters = fit()
    with workers():
        if not (OUT / "reader-status.json").exists():
            calibrate()
        for rep in SEEDS:
            adapter = read(CHECKPOINT / f"{name(rep)}.json")["adapter"]
            evaluate("dev", name(rep), adapter)
            if args.stage in ("test", "all"):
                evaluate("test", name(rep), adapter)


if __name__ == "__main__":
    main()
