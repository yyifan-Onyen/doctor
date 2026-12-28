"""Fixed feedback curves for the public four-turn problem.

A grade is charged by the fitting or gate interface, never by the feature
constructor. A separate full audit follows the binding of the decision.
The test analysis requires the original test seals and reuses their logits.
"""
import argparse
import itertools
from dataclasses import dataclass
from statistics import mean

import numpy as np

from . import local_vote as lv, one_bit as bit, seal
from .engine import RUN, cached, checksum, identity
from .make import RESULTS
from .measure import inference, summarize
from .search import SEEDS, SIZES

ROOT = RUN / "public-window"
REGISTRY = ROOT / "study.json"
BUDGET = 64
OPTIONS = (*bit.ORDINARY, *(f"{order}-{a}" for order, a in
                           itertools.product(bit.PAIRS, ("single", "propagate"))))
OTHERS = tuple(s for s in OPTIONS if s != bit.MAIN)
DESIGN = "constant"
FIELDS = ("joint", "full", "unsupported", "hit")


def registry():
    names = ("block_design one_bit one_bit_study public_links local_vote efficient contrast_terms "
             "aggregate experts infer record make search measure strong_rules")
    return dict(
        data=identity(RESULTS / "manifest.json"), sizes=list(SIZES), seeds=list(SEEDS),
        methods=list(OPTIONS), order=list(bit.PAIRS), n=bit.POOL, budgets=list(bit.PAY),
        choice=bit.MAIN, basis=DESIGN, fields=list(FIELDS),
        contrast="volume-propagate minus volume-single and turn, B=64, first ungated then approved",
        annotation="retrospective only, labels obtained on public permitted actions",
        permission="development extension before test, prior results inform the representation",
        code={s: identity(f"revisit/{s}.py") for s in names.split()},
    )


def stamp():
    record = seal.read(REGISTRY)
    assert record == registry()
    return checksum(record)


def policy(b, t, budget, name):
    return ROOT / "models" / str(b) / str(t) / f"{name}-{budget}.json"


def fit_once(links, inputs, kernel, ordered, quota, arm):
    idx = ordered[:quota]
    assert len(idx) == quota
    rows, y, log = bit.acquire(links, inputs, idx, arm)
    assert quota == len(log) and arm in ("single", "propagate")
    params, info = lv.solve(kernel[np.ix_(rows, rows)], y, False)
    coef = np.zeros(len(inputs))
    coef[rows] = params
    assert len(coef) == len(kernel)
    return dict(bill=log, labels=y.tolist(), rows=rows.tolist(), dual=coef.tolist(), design=DESIGN,
                train=info, grade_count=len(log), quota=quota, exposure=len(y))


@dataclass
class Batch:
    features: lv.Features
    gram: np.ndarray

    @classmethod
    def new(cls, train, b, part):
        h = lv.Cases.init(b, part)
        f = lv.Features.build(h, train)
        return cls(f, f.kernel(DESIGN))

    def evaluate(self, policies):
        obs = self.features.cases.block.obs
        first = self.features.cases.block.first
        numeric = [o.numeric for o in obs]
        values = (self.gram @ np.asarray([p["dual"] for p in policies]).T).T
        out = []
        for p, row in zip(policies, values, strict=True):
            decisions = [o.select(m if m is not None else early if abs(x) <= 1.e-10 else int(x<0))
                         for x, o, m, early in zip(row.tolist(), obs, numeric, first, strict=True)]
            if p["quota"] == BUDGET or min(map(abs, row.tolist())) < 1.e-8:
                assert self.features.predict(p)[0] == decisions
            out.append(decisions)
        return out


def train(b):
    plan = stamp()
    fit = lv.Cases.init(b, "fit")
    links = bit.expose(fit.block)
    gram = lv.Features.build(fit, fit).kernel(DESIGN)
    validation = {a: Batch.new(fit, b, a) for a in ("screen", "confirm")}
    banks = {a: bit.expose(d.features.cases.block) for a, d in validation.items()}
    for t in SEEDS:
        orders, logs = bit.anchor_rows(links, fit.block.obs, t, gram)
        seal.commit(ROOT / "pools" / str(b) / f"{t}.json", dict(plan=plan, orders=orders, gains=logs))
        work = []
        for n, method in itertools.product(bit.PAY, OPTIONS):
            tag, level = ("single", method) if method in bit.ORDINARY else method.split("-")[::-1]
            model = fit_once(links, fit.block.obs, gram, orders[level], n, tag)
            model.update(study=plan, seed=t, size=b, method=method, order=level, information=tag,
                         observations=checksum(orders[level][:n]), checks={})
            work.append(model)
        for part, data in validation.items():
            before = data.features.cases.reference()
            decisions = data.evaluate(work)
            for model, candidate in zip(work, decisions, strict=True):
                gate, costs = bit.verify(banks[part], before, candidate, part)
                model["checks"][part] = dict(gate=gate, **costs)
        for m in work:
            d = m["checks"]
            m["charge"] = m["grade_count"] + sum(a["n"] for a in d.values())
            m["approved"] = bool(d["screen"]["gate"] and d["confirm"]["gate"]["accepted"])
            assert m["charge"] <= m["quota"]+1024
            seal.commit(policy(b, t, m["quota"], m["method"]), m)
        print(b, "fit", t, len(work), "approved", sum(m["approved"] for m in work), flush=True)


def stored(b, t):
    plan = stamp()
    out = []
    for quota, name in itertools.product(bit.PAY, OPTIONS):
        m = seal.read(policy(b, t, quota, name))
        assert m["study"] == plan and m["size"] == b and m["seed"] == t
        assert m["quota"] == quota == m["grade_count"] == len(m["bill"])
        assert m["method"] == name and len(m["dual"]) == 1280
        out.append(m)
    return out


def audit(b):
    # External audit after decisions have been committed, never used in fitting.
    fit = lv.Cases.init(b, "fit")
    labels = [o.truth(lv.grade(r, o.anchor())["hit"])
              for o, r in zip(fit.block.obs, fit.block.rows, strict=True)]
    validation = {a: Batch.new(fit, b, a) for a in ("screen", "confirm")}
    checks = {}
    for t in SEEDS:
        records = stored(b, t)
        rows = {(m["quota"], m["method"]): m for m in records}
        for n, k in itertools.product(bit.PAY, bit.PAIRS):
            one, both = [rows[n, k+"-"+tag] for tag in ("single", "propagate")]
            assert one["bill"] == both["bill"] and one["observations"] == both["observations"]
        for m in records:
            assert m["labels"] == [labels[i] for i in m["rows"]]
        for phase, x in validation.items():
            c = x.features.cases
            baseline = c.paid(c.reference(), phase, [])
            for m, actions in zip(records, x.evaluate(records), strict=True):
                proposed = c.paid(actions, phase, [])
                result = lv.eligible(baseline, proposed) if phase == "screen" else lv.audit(baseline, proposed)
                assert m["checks"][phase]["gate"] == result
                assert checksum(actions) == m["checks"][phase]["decision"]
                checks[str(policy(b, t, m["quota"], m["method"]))] = checksum(m)
    seal.commit(ROOT / "audit" / f"{b}.json", dict(study=stamp(), models=checks))
    print("Matched full audit", b, len(checks), flush=True)


def report(part, b):
    check = seal.read(ROOT / "audit" / f"{b}.json")
    assert check["study"] == stamp()
    if part == "test":
        assert all(seal.finished(size) for size in SIZES)
    fit = lv.Cases.init(b, "fit")
    val = Batch.new(fit, b, part)
    rows = val.features.cases.block.rows
    post = cached(b, part, "end")

    def scores(actions):
        table = summarize(rows, actions, post)
        return {k: [z[k] for z in table["groups"]] for k in FIELDS} | {"actions": checksum(actions)}

    ref = scores(val.features.cases.reference())
    results = {str(n): {m: [] for m in OPTIONS} for n in bit.PAY}
    for trial in SEEDS:
        seq = stored(b, trial)
        for m, choices in zip(seq, val.evaluate(seq), strict=True):
            path = policy(b, trial, m["quota"], m["method"])
            assert checksum(m) == check["models"][str(path)]
            final = scores(choices)
            results[str(m["quota"])][m["method"]].append(dict(
                seed=trial, final=m["approved"], grade_count=m["grade_count"], charge=m["charge"],
                scores=final, paid=checksum(m["bill"]), record=identity(path)))
    plots, contrasts = {}, {}
    for n, block in results.items():
        arr = {}
        for m, outcomes in block.items():
            for label in ("raw", "approved"):
                chosen = [s["scores"] if label == "raw" or s["final"] else ref for s in outcomes]
                arr[m, label] = {k: np.asarray([u[k] for u in chosen], float) for k in FIELDS}
            plots.setdefault(n, {})[m] = dict(
                accept=sum(u["final"] for u in outcomes), total=mean(u["charge"] for u in outcomes),
                profile=[u["charge"] for u in outcomes],
                raw={k: float(z.mean()) for k, z in arr[m, "raw"].items()},
                approved={k: float(z.mean()) for k, z in arr[m, "approved"].items()})
        for label in ("raw", "approved"):
            print(b, part, n, label, *[round(100*plots[n][m][label]["joint"], 2) for m in OPTIONS], flush=True)
            if n == str(BUDGET):
                contrasts[label] = {m: {key: inference(
                    (arr[bit.MAIN, label][key]-arr[m, label][key]).mean(axis=0),
                    safety=(key == "unsupported")) for key in FIELDS} for m in OTHERS}
    seal.commit(ROOT / part / f"{b}.json", dict(study=stamp(), controls=checksum(check), plots=plots,
                                               primary=contrasts, results=results, baseline=ref))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("part", choices=("register", "check", "train", "audit", "dev", "test"))
    cli.add_argument("sizes", type=int, nargs="*", default=SIZES)
    args = cli.parse_args()
    assert set(args.sizes) <= set(SIZES)
    if args.part == "register":
        if not REGISTRY.exists():
            assert all(not any((RUN / "columns" / str(b)).glob("test*/*")) for b in SIZES)
        seal.commit(REGISTRY, registry())
    if args.part in ("check", "register"):
        print(stamp(), OPTIONS, flush=True)
    else:
        for size in args.sizes:
            if args.part == "train":
                train(size)
            elif args.part == "audit":
                audit(size)
            else:
                report(args.part, size)
