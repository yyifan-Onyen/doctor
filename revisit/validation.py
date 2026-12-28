"""Independent counterfactual replay and predictive ranking.

Partial gates are a development diagnostic. Policies sent to the test split
must have passed the original, full certification loop.
"""
import argparse
import json
import math
from collections import Counter
from functools import lru_cache
import numpy as np
from . import search, stability
from .engine import RUN, cached, checksum, identity
from .make import load
from .measure import summarize, inference
from .policy import read_columns, render
from .record import public
from .seal import commit

ROOT = RUN / "diagnostics" / "validation"
VARIANTS = ("original", "skip-break", "skip-gain", "skip-risk", "predict")
ARMS = ("paired", "hidden")
METRICS = ("joint", "full", "hit", "unsupported")


def low_tail(n, a, b, maximum):
    """Mass at 0..maximum of a beta-binomial with n draws."""
    assert 0 <= maximum <= n and a > 0 and b > 0
    lg = math.lgamma
    p = math.exp(lg(n+b) - lg(b) + lg(a+b) - lg(n+a+b))
    yield p
    for k in range(maximum):
        p *= (n-k)*(a+k)/((k+1)*(b+n-k-1))
        yield p


@lru_cache(maxsize=200000)
def utility(fixes, breaks, unchanged, n=192, cap=5, minimum=4):
    """Dirichlet predictive gain, integrated over successful counts only."""
    assert min(fixes, breaks, unchanged) >= 0 and 2*cap+minimum <= n
    a, b, c = fixes+0.5, breaks+0.5, unchanged+0.5
    acc = []
    for losses, prob in enumerate(low_tail(n, b, a+c, cap)):
        remaining = n-losses
        # F | B is beta-binomial on the remaining draws. Compute the
        # truncated moment by removing the short, rejected lower tail.
        rejected = math.fsum((f-losses)*mass for f, mass in
                             enumerate(low_tail(remaining, a, c, losses+minimum-1)))
        gain = remaining*a/(a+c) - losses - rejected
        acc.append(prob*max(0., gain))
    return math.fsum(acc)


def score(info, paired, mode):
    original = search.best_key(info)
    if mode != "predict":
        return original
    scale = 1 if paired else 4
    a, b = info["fixes"], info["breaks"]
    c = info["n"]-a-b
    return (utility(a/scale, b/scale, c/scale), *original)


def certificate(before, after, mode):
    audit = search.audit(before, after)
    assert audit["n"] == 192
    flags = {"skip-break": audit["breaks"] <= 5,
             "skip-gain": audit["net"] >= 4,
             "skip-risk": audit["unsupported_delta"] <= .01}
    assert audit["accepted"] == all(flags.values())
    if mode.startswith("skip"):
        audit = dict(audit, accepted=all(f or k == mode for k, f in flags.items()))
    return audit


def replay(bank, seed, paired, mode):
    assert mode in VARIANTS and bank.kind == "evidence"
    cfg = bank.origin
    pay = search.Budget(bank)
    rounds = []
    misses = 0
    for step in range(4):
        cost = pay.feedback
        variants = bank.edits(cfg)
        fit, extra, order, blocks = search.randomization(seed, step, len(variants))
        old = pay.ask("discover", "fit", fit, cfg)
        gains = []
        for idx in order:
            name, alternative = variants[idx]
            used = blocks[idx]
            before = search.pick(old, used)
            after = pay.ask("discover", "fit", [fit[i] for i in used], alternative)
            if search.eligible(before, after):
                x = search.rankinfo(before, after, paired)
                gains.append((name, alternative, score(x, paired, mode)))
        assert pay.feedback-cost == 4096
        top = sorted(gains, key=lambda x:x[-1], reverse=True)[:4]
        row = dict(ranking=[r[0] for r in top], proposed=None, accepted=False, audit=None)
        if top:
            screen = list(range(64*step, 64*(step+1)))
            def compare(candidate):
                a = pay.ask("replay", "fit", extra, candidate)
                b = pay.ask("screen", "screen", screen, candidate)
                return b.prepend(a)
            anchor = compare(cfg)
            def value(t):
                return score(search.rankinfo(anchor, compare(t[1]), paired), paired, mode)
            name, alternative, _ = max(top, key=value)
            chunk = list(range(192*step, 192*(step+1)))
            check = certificate(pay.ask("confirm", "confirm", chunk, cfg),
                                pay.ask("confirm", "confirm", chunk, alternative), mode)
            row.update(proposed=name, accepted=check["accepted"], audit=check)
            if row["accepted"]:
                cfg = alternative
        row["feedback"] = pay.feedback - cost
        assert row["feedback"] <= 8192
        rounds.append(row)
        misses = 0 if row["accepted"] else misses+1
        if misses == 3:
            break
    assert pay.feedback <= search.LIMIT
    return dict(config=cfg, accepted=sum(d["accepted"] for d in rounds), feedback=pay.feedback,
                rounds=rounds, ledger=checksum(pay.calls)), checksum(pay.calls[:13])


def filename(b):
    return ROOT / f"{b}-full.json"


def freeze(b):
    bank = stability.Reuse(b)
    ref = json.loads(stability.filename(b).read_bytes())
    known = dict((x['seed'], x) for x in ref["sequences"])
    for t in search.SEEDS:
        known[t] = {}
        for arm in ARMS:
            f = RUN/"search"/str(b)/f"evidence-{arm}-{t}.json"
            orig = json.loads(f.read_bytes())
            known[t][arm] = stability.trace(orig)
            known[t]["initial"] = checksum(orig["ledger"][:13])
    assert len(known) == 259
    for variant in VARIANTS:
        sequences = []
        for t in (*search.SEEDS, *stability.REPEATS):
            row = {"seed": t, "initial": known[t]["initial"]}
            for arm in ARMS:
                row[arm], h = replay(bank, t, arm == "paired", variant)
                assert h == row["initial"]
                if variant == "original":
                    assert checksum(known[t][arm]) == checksum(row[arm]), (b, arm, t)
                elif variant == "predict":
                    assert all(r["audit"] is None or r["accepted"] ==
                               (r["audit"]["net"] >= 4 and r["audit"]["breaks"] <= 5 and
                                r["audit"]["unsupported_delta"] <= .01)
                               for r in row[arm]["rounds"])
            sequences.append(row)
        f = filename(b) if variant == "predict" else ROOT / f"{b}-{variant}.json"
        commit(f, dict(size=b, mode=variant, initial=identity(str(stability.filename(b))),
                       implementation=identity(__file__), sequences=sequences))
        print(b, variant, len(sequences)*2, checksum(sequences), flush=True)
    bank.outcome.cache_clear()


def summarize_matrix(m):
    return dict(zip(METRICS, m.mean((0, 1)).tolist(), strict=True))


def report(b, split):
    if split == "test":
        from .seal import finished
        finished(b)
    docs = load(split)
    turns = list(map(public, docs))
    obs = read_columns(b, turns, split)
    post = cached(b, split, "end")
    @lru_cache(None)
    def vector(cfg):
        u = [render(t, v, cfg) for t, v in zip(turns, obs, strict=True)]
        out = summarize(docs, u, post)
        return np.asarray([[r[k] for k in METRICS] for r in out["groups"]], float)
    results = {}
    matrices = {}
    modes = VARIANTS if split == "dev" else ("original", "predict")
    for m in modes:
        f = filename(b) if m == "predict" else ROOT / f"{b}-{m}.json"
        log = json.loads(f.read_bytes())
        assert log["implementation"] == identity(__file__)
        assert log["mode"] == m and log["size"] == b
        assert log["initial"] == identity(str(stability.filename(b)))
        assert [z["seed"] for z in log["sequences"]] == [*search.SEEDS, *stability.REPEATS]
        for label, collection in [("three", log["sequences"][:3]), ("orders", log["sequences"][3:])]:
            info = {}
            for arm in ARMS:
                keys = [search.config_tuple(r[arm]["config"]) for r in collection]
                counts = Counter(keys)
                matrix = np.stack([vector(k) for k in keys])
                matrices[m, label, arm] = matrix
                info[arm] = dict(outcomes=summarize_matrix(matrix),
                                 configs=counts.most_common(), accepted=stability.spread(
                                     [v[arm]["accepted"] for v in collection]),
                                 feedback=stability.spread([v[arm]["feedback"] for v in collection]))
            delta = matrices[m, label, "paired"] - matrices[m, label, "hidden"]
            info["by_order"] = delta.mean(1).tolist()
            info["contrast"] = {k:stability.spread(delta[:, :, j].mean(1))
                                for j, k in enumerate(METRICS)}
            if m == "predict":
                info["cases"] = {k:inference(delta[:, :, j].mean(0), safety=k=="unsupported")
                                 for j, k in enumerate(METRICS)}
            if m != "original":
                for arm in ARMS:
                    change = matrices[m, label, arm] - matrices["original", label, arm]
                    info[arm]["vs_original"] = summarize_matrix(change)
            print(b, split, m, label, "paired / hidden / diff",
                  *(round(100*info[arm]["outcomes"]["joint"], 3) for arm in ARMS),
                  round(100*delta[:, :, 0].mean(), 3), flush=True)
            results[m, label] = info
    commit(ROOT / f"{b}-{split}-scores.json", {"-".join(k):v for k,v in results.items()})
    vector.cache_clear()


def checks():
    lg = math.lgamma
    for size in (9, 192):
        for f, b, rest in [(0, 0, 32), (5, 7, 20), (45, .75, 35.25), (0, 1, 0), (128, 0, 0)]:
            cap, cut = (2, 3) if size == 9 else (5, 4)
            abc = (f+.5, b+.5, rest+.5)
            total = sum(abc)
            brute = 0.
            z = 0.
            for win in range(size+1):
                for loss in range(size+1-win):
                    outcomes = (win, loss, size-win-loss)
                    logprob = lg(size+1)+lg(total)-lg(size+total)+sum(
                        lg(x+a)-lg(a)-lg(x+1) for x,a in zip(outcomes, abc, strict=True))
                    z += math.exp(logprob)
                    if loss <= cap and win-loss >= cut:
                        brute += math.exp(logprob)*(win-loss)
            expected = utility(f, b, rest, size, cap, cut)
            assert math.isclose(z, 1., abs_tol=1e-10)
            assert math.isclose(brute, expected, abs_tol=1e-10), (brute, expected)
    print("Predictive moments match enumerated Dirichlet-multinomial")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=["freeze", "dev", "test", "checks"])
    cli.add_argument("sizes", nargs="*", type=int, default=[4, 8])
    args = cli.parse_args()
    if args.phase == "checks":
        checks()
    else:
        for b in args.sizes:
            if args.phase == "freeze":
                freeze(b)
            else:
                report(b, args.phase)
