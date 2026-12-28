"""Reapply a frozen end-to-end interview evaluation under a second rating regime.

The public inputs, keyword movement, balanced allocation, first decisions,
factorization, and simultaneous uncertainty calculation are shared with the
earlier study. The two selection histories and all receipts remain separate.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import math

import numpy as np

from . import recall_frames as f, recall_modes as model, recall_stats as stats
from . import seal, standard_input as ratings, standard_plan as plan, swap_state
from .engine import MODELS, cached, checksum, choose, column, identity

OUT = plan.ROOT / "memory-results"
FILES = ("revisit/ordinary_memory.py", "drsi/ordinary_memory.py", "drsi/ordinary_memory.sh")
JUDGES = ("mistral", "oss120", "ordinary")


def design():
    return dict(scope=plan.verify(), protocol=plan.base.verify(), reader=ratings.verify(),
                inventory=ratings.memory(), code={k: identity(k) for k in FILES},
                threshold=32, ratings=list(JUDGES), prediction=plan.FOLLOW,
                known="One reserve first-decision summary, authored replies and the first "
                "screen can be known. No ordinary memory rating or ordinary-screen "
                "post-question prediction has been made.")


@lru_cache(None)
def verify():
    d = design()
    assert d == seal.read(OUT / "method.json")
    return checksum(d)


def register():
    assert not OUT.exists() and not (ratings.ROOT / "memory").exists()
    for b in stats.SIZES:
        assert not column(b, plan.FOLLOW, "direct").parent.exists()
    seal.commit(OUT / "method.json", design())
    return verify()


def votes(tag):
    """Put each response back into event space before comparing readers."""
    bank, cost = ratings.results(*ratings.CLOSE)
    _, order, metadata = f.validation_rows(tag, "oss120")
    assert list(bank) == order
    groups = defaultdict(list)
    for row in metadata:
        index = row["n"]
        assert len(groups[index]) == 2 * row["wording"] + row["swap"]
        answer = "ABCDE?".index(bank[row["code"]]["answer"])
        groups[index].append(row["order"][answer] if answer < 4 else answer)
    assert all(len(x) == 4 for x in groups.values())
    return dict(flags=dict(groups), cost=cost, status=dict(Counter(v["status"] for v in bank.values())))


def counts(entries, group):
    subsets = [seq for n in range(1, len(JUDGES)+1) for seq in combinations(JUDGES, n)]
    report = {}
    for state in f.STATE:
        rows = [q for q in entries if q["state"] == state]
        flags = {k: {q["n"] for q in rows if f.complies(q, group[k])} for k in JUDGES}
        retained = {"+".join(seq): len(set.intersection(*(flags[k] for k in seq))) for seq in subsets}
        equal = {}
        for a, b in combinations(JUDGES, 2):
            pairs = [(group[a][q["n"]], group[b][q["n"]]) for q in rows]
            # Agreement on an unparseable answer is never affirmative evidence.
            exact = sum(x == y and 5 not in x for x, y in pairs)
            same = sum(l == r and l != 5 for x, y in pairs for l, r in zip(x, y, strict=True))
            equal[f"{a}+{b}"] = dict(exact=exact, individual=same,
                                    passed=len(rows)-len(flags[a] ^ flags[b]))
        report[state] = dict(n=len(rows), passed=retained, agreement=equal)
    return report


@lru_cache(None)
def selection():
    mark = verify()
    tag = plan.base.verify()
    sample = f.check_sample(tag)
    data = {k: f.ratings(tag, k) for k in f.JUDGES}
    data["ordinary"] = votes(tag)
    rows = sample["sample"]
    group = {k: v["flags"] for k, v in data.items()}
    assert all(set(v) == {q["n"] for q in rows} for v in group.values())
    screens = {name: f.partition(rows, lambda q: f.complies(q, group["mistral"])
                                and f.complies(q, group[name])) for name in JUDGES[1:]}
    raw = f.partition(rows, lambda _: True)
    old, new = screens["oss120"], screens["ordinary"]
    assert len(raw) >= 32
    for batch in (old, new, raw):
        assert len({q["n"] for q in batch}) == len(batch) and len(batch) % 32 == 0
    if len(old) >= 32:
        primary = f.selection(tag)
        assert primary["raw"] == raw and primary["screened"] == old
    else:
        assert not (f.ROOT / "assign.json").exists()
    return dict(plan=mark, sample=checksum(sample), ratings={k: checksum(v) for k, v in data.items()},
                report=counts(rows, group), original=len(old), original_hash=checksum(old),
                shared=len({q["n"] for q in old} & {q["n"] for q in new}),
                status=data["ordinary"]["status"], cost=data["ordinary"]["cost"], raw=raw,
                screened=new, available=[v for v in model.VIEWS if v == "raw" or len(new) >= 32])


def assign():
    z = selection()
    seal.commit(OUT / "assign.json", z)
    print("Screen counts", z["report"])
    print("Old / ordinary / raw", z["original"], len(z["screened"]), len(z["raw"]), checksum(z))
    return checksum(z)


@lru_cache(None)
def selected():
    doc = seal.read(OUT / "assign.json")
    assert checksum(doc) == checksum(selection())
    return doc


@lru_cache(None)
def grid():
    chosen = selected()
    # The original grid takes exactly two views and de-duplicates by prompt.
    # Never score, label or count a second panel if only raw is available.
    panels = {v: chosen[v] if v in chosen["available"] else chosen["raw"] for v in model.VIEWS}
    return model.grid(swap_state.corpus("reserve"), panels)


def letters(name):
    assert name in model.READS
    return "AB" if name in model.READS[:2] else "ABCD"


def manifest(b):
    files = {}
    for name, requests in grid().items():
        path = column(b, plan.FOLLOW, name)
        meta = seal.read(path.with_suffix(".json"))
        alphabet = letters(name)
        assert meta["model"] == str(MODELS[b]) and meta["temperature"] == meta["trial"] == 0
        assert meta["adapter"] == "base" and meta["alphabet"] == alphabet and meta["limit"] == 1
        assert meta["renderer"] == identity("drsi/chat.py") and meta["engine"] == identity("revisit/engine.py")
        assert meta["digest"] == checksum(requests)
        assert meta["n"] == len(requests) == len(set(requests)) == meta["unique"]
        replies = cached(b, plan.FOLLOW, name)
        assert len(replies) == len(requests)
        for row in replies:
            assert not row["memoized"] and row["finish"] == "menu"
            assert len(row["score"]) == len(alphabet) and all(map(math.isfinite, row["score"]))
            assert row["text"] == alphabet[choose(row["score"])]
        files[name] = dict(file=identity(path), meta=checksum(meta), n=len(requests))
    return dict(b=b, plan=verify(), assignment=checksum(selected()), columns=files)


def done(b):
    doc = manifest(b)
    seal.commit(OUT / f"predicted-{b}.json", doc)
    print("Predictions", b, checksum(doc))


@lru_cache(None)
def complete():
    seals = []
    for b in stats.SIZES:
        doc = manifest(b)
        assert doc == seal.read(OUT / f"predicted-{b}.json")
        seals.append(checksum(doc))
    return checksum([verify(), seals])


def size(b):
    stamp = complete()
    actions, initial = stats.openings(b)
    choices = selected()
    rows = swap_state.corpus("reserve")
    assert all(v.shape[1] == len(rows) == 4*768 for v in actions.values())
    answers = {k: {p: r["score"] for p, r in zip(ps, cached(b, plan.FOLLOW, k), strict=True)}
               for k, ps in grid().items()}
    views = {}
    for view in choices["available"]:
        scores, source, states, regret = [], [], [], []
        for group, spec, prompts in model.examples(rows, choices[view]):
            low = 4*group
            initial_per_source = {k: v[:, low:low+4] for k, v in actions.items()}
            forecast, loss = stats.score_reply(prompts, lambda k, text: answers[k][text])
            local = {(i-low, j): v for (i, j), v in forecast.items()}
            scores.append(stats.evaluate(rows[low:low+4], initial_per_source, local, spec["state"]))
            source.append(group)
            states.append(spec["state"])
            regret.extend(loss)
        total = np.stack(scores)
        assert len(source) == len(set(source)) == len(choices[view]) >= 32
        assert total.shape == (len(source), len(stats.TRAVEL), len(model.COLUMNS), len(stats.METRICS), 2)
        assert (total[..., 0] <= total[..., 1] + 1.e-10).all()
        assert np.array_equal(total[:, :, 6], total[:, :, 9])
        blocks = total.reshape((-1, 8, *total.shape[1:])).sum(1)
        assert (blocks.sum(0)[..., 1] > 0).all()
        views[view] = dict(groups=source, types=states, regret=list(map(float, regret)),
                           blocks=blocks.tolist(), full=total[..., 1, 0].tolist())
    obj = dict(stage=stamp, size=b, initial=initial, views=views, program=identity(__file__))
    seal.commit(OUT / f"readout-{b}.json", obj)
    print("Read", b, checksum(obj))
    return checksum(obj)


def combine():
    stamp = complete()
    docs = [seal.read(OUT / f"readout-{b}.json") for b in stats.SIZES]
    for b, doc in zip(stats.SIZES, docs, strict=True):
        assert doc["program"] == identity(__file__) and doc["stage"] == stamp and doc["size"] == b
        assert doc["initial"] == checksum(seal.read(stats.first.path(b, "reserve")))
        assert sorted(doc["views"]) == sorted(selected()["available"])
    reports = {}
    for view in selected()["available"]:
        pair = [doc["views"][view] for doc in docs]
        assert pair[0]["groups"] == pair[1]["groups"] and pair[0]["types"] == pair[1]["types"]
        cube = np.array([v["blocks"] for v in pair]).swapaxes(0, 1)
        reports[view] = stats.estimate(cube)
        print(view, "sources", len(pair[0]["groups"]))
        for k, v in reports[view]["contrasts"]["main"]["values"].items():
            print(k, v)
    doc = dict(stamp=stamp, files=[checksum(d) for d in docs], views=reports,
               metrics=stats.METRICS, paths=stats.PATHS, model=selected()["report"])
    seal.commit(OUT / "analysis.json", doc)
    return checksum(doc)


if __name__ == "__main__":
    parser = ArgumentParser()
    calls = dict(register=register, verify=verify, assign=assign, complete=complete, report=combine)
    parser.add_argument("action", choices=(*calls, "read", "analyze"))
    parser.add_argument("--size", type=int, choices=stats.SIZES)
    args = parser.parse_args()
    if args.action == "read":
        size(args.size)
    elif args.action == "analyze":
        for size_id in stats.SIZES:
            size(size_id)
        print(combine())
    else:
        print(calls[args.action]())
