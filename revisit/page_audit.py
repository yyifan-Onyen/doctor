"""Independent ShARC decision audit, using the archived raw JSON and opaque IDs.

Only reads pre-existing decisions. No prediction is fitted or ranked here.
Use lowercased string identities as in the Discern CombinedEvaluator, and
exact ratios from integer counts. The archive stays on this project's RAID.
"""
import argparse
import json
import math
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction

from . import context_study as context
from . import sharc as corpus
from . import sharc_calibration as cal
from . import sharc_lock as barrier
from . import sharc_results as primary
from .engine import checksum, identity
from .seal import read, commit

TAGS = ("yes", "no", "more", "irrelevant")
PER_PAIR = ("all", "change", "stable", "ask")


def canonical(answer):
    answer = answer.lower()
    return answer if answer in ("yes", "no", "irrelevant") else "more"


def archive(part):
    if part == "test":
        barrier.verify()
        context.pin()
    else:
        assert part == "dev"
    assert identity(corpus.ARCHIVE) == corpus.SHA
    with zipfile.ZipFile(corpus.ARCHIVE) as z:
        raw = json.loads(z.read(f"sharc1-official/json/sharc_{part}.json"))
    truth = {}
    registry = defaultdict(lambda: defaultdict(list))
    for r in raw:
        uid = r["utterance_id"]
        assert uid not in truth
        truth[uid] = canonical(r["answer"])
        if not r["history"]:
            continue
        script = [{k.replace("_", ""): v for k, v in q.items()} for q in r["history"]]
        replies = tuple(q["followupanswer"] for q in script)
        prompts = tuple(q["followupquestion"] for q in script)
        key = (r["snippet"], r["question"], r["scenario"], prompts, replies[:-1])
        registry[key][replies[-1]].append(uid)
    sets = defaultdict(list)
    for choices in registry.values():
        if not all(len({truth[k] for k in choices[side]}) == 1 for side in ("Yes", "No")):
            continue
        pair = choices["Yes"][0], choices["No"][0]
        a, b = map(truth.get, pair)
        sets["all"].append(pair)
        sets["change" if a != b else "stable"].append(pair)
        if (a == "more") != (b == "more"):
            sets["ask"].append(pair)
    return truth, sets


def rates(truth, sets, response):
    assert response.keys() == truth.keys()
    counts = Counter((truth[k], canonical(response[k])) for k in sorted(truth))
    matrix = [[counts[a, b] for b in TAGS] for a in TAGS]
    assert sum(map(sum, matrix)) == len(truth)
    recall = {t: Fraction(matrix[i][i], sum(matrix[i])) for i, t in enumerate(TAGS)}
    correct = sum(counts[t, t] for t in TAGS)
    stopping = sum(v for (a, b), v in counts.items() if (a == "more") == (b == "more"))
    results = dict(
        micro=Fraction(correct, len(truth)), macro=sum(recall.values()) / 4, **recall,
    )
    results["ask-stop"] = Fraction(stopping, len(truth))
    won = {}
    for key in PER_PAIR:
        won[key] = sum(all(truth[k] == canonical(response[k]) for k in pair)
                       for pair in sets[key])
        results[key] = Fraction(won[key], len(sets[key])) if sets[key] else None
    details = dict(confusion=matrix, won=won, right=correct, boundary=stopping)
    return details, results


def rejoin(truth, sets, rows, estimates, labels, signals):
    uids = [r.uid for r in rows]
    assert len(truth) == len(uids) == len(set(uids))
    assert {uid: TAGS[r.outcome] for uid, r in zip(uids, rows, strict=True)} == truth
    assert estimates.keys() == labels.keys() == signals.keys()
    checked = {}
    for name, v in labels.items():
        assert checksum(v.tolist()) == signals[name]
        estimate = estimates[name]
        assert len(v) == estimate["sizes"]
        reports, summaries = [], []
        for pred, baseline in zip(v, estimate["seeds"], strict=True):
            assert len(pred) == len(uids) and all(0 <= label < 4 for label in pred)
            output = {uid: TAGS[label] for uid, label in zip(uids, pred, strict=True)}
            report, summary = rates(truth, sets, output)
            assert report["confusion"] == baseline["confusion"]
            for metric in PER_PAIR:
                assert len(sets[metric]) == baseline["pairs"][metric]["n"]
                assert report["won"][metric] == baseline["pairs"][metric]["solved"]
            reports.append(report)
            summaries.append(summary)
        exact = {}
        assert summaries[0].keys() == estimate["results"].keys()
        for key, original in estimate["results"].items():
            x = [m[key] for m in summaries]
            if x[0] is None:
                assert not any(x) and original["value"] is None
                exact[key] = None
                continue
            mean = sum(x) / len(x)
            assert math.isclose(mean, original["value"], rel_tol=0, abs_tol=1e-12)
            exact[key] = (mean.numerator, mean.denominator)
        checked[name] = dict(aggregate=exact, single=reports)
    return checked


def recompute(part, trial=False):
    if trial:
        assert part == "dev"
    truth, sets = archive(part)
    rows = corpus.records(part)
    fold = cal.folds(rows) if part == "dev" else None
    if trial:
        one = primary.compute(part, fake=True)
        two = cal.compute(part, fake=True)
        three = context.compute(part, fake=True)
        solution = {}
        fixed = {}
    else:
        one = read(primary.file(part))
        two = read(cal.path(part))
        three = read(context.destination(part))
        assert not one["sanity"] and not two["synthetic"] and not three["fake"]
        assert one["part"] == two["part"] == three["part"] == part
        solution = read(context.MODEL)["sizes"]
        fixed = read(cal.WEIGHTS)["params"]
    ordinary, receipt = primary.ballots(part, fake=trial)
    assert receipt == one["receipt"]
    calibrated, modified = {}, {}
    for b in corpus.SIZES:
        features = cal.s.Features.build(b, part, fake=trial)
        bank = context.view.Bank.read(b, part, trial)
        if trial:
            fixed[str(b)] = cal.fitset(features, rows)
            solution[str(b)] = context.view.solve(bank, rows)
        labels, support = cal.readset(features, fixed[str(b)], fold)
        calibrated.update({f"{b}/{k}":v for k,v in labels.items()})
        values = context.view.logits(bank, solution[str(b)], fold)
        values[context.REF] = support[cal.FULL]
        modified[f"{b}/prior"] = bank.majority[None]
        for mode, scores in values.items():
            z = context.view.project(scores, bank.support)
            for key, pred in zip(context.RULES, z, strict=True):
                modified[f"{b}/{mode}/{key}"] = pred[None]
    summary = dict(
        archive=corpus.SHA, split=part, observations=len(truth),
        pairs={k:len(sets[k]) for k in PER_PAIR},
        labels=Counter(truth.values()),
        reports=[checksum(x) for x in (one, two, three)],
        batches={},
    )
    for tag, scores, predictions, signals in (
        ("single", one["all"], ordinary, one["signals"]),
        ("calibrated", two["estimates"], calibrated, two["labels"]),
        ("context", three["estimates"], modified, three["labels"]),
    ):
        summary["batches"][tag] = rejoin(truth, sets, rows, scores["methods"], predictions, signals)
        print(tag, "systems", len(predictions), "arrays", sum(map(len,predictions.values())))
    if not trial:
        commit(corpus.ROOT / "independent-counts" / f"{part}.json", summary)
    print("practice" if trial else part, summary["pairs"], checksum(summary))


if __name__ == "__main__":
    entry = argparse.ArgumentParser()
    entry.add_argument("part", choices=("dev", "test", "practice"))
    task = entry.parse_args().part
    recompute("dev" if task == "practice" else task, task == "practice")
