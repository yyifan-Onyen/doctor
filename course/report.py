"""Tables and the pre-set decision of version 2.

  python -m course.report RUN [--judge mistral24b] [--split test]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from mgate.judge import CTRS
from mgate.report import holm, paired

from .measure import CORE, STRICT, summary
from .table import DATA, CourseTable
from .play import RUNS

PERCENT = ["core", "found", "facts", "homework", "core_ignoring_rituals", "strict", "started", *(f"pass_{c}" for c in STRICT), *(f"core_without_{c}" for c in CORE), *(f"strict_without_{c}" for c in STRICT),
           "core_min1", "core_min2", "core_min5", "core_any_distress", "milestones", "harm"]
OTHER = ["ctrs", "peak", "calls", "tokens"]
REFS, MARGIN = ("cot", "protocol"), -0.3  # systems to beat; largest loss of CTRS that is still accepted (our choice)


def measure(d: dict, j: dict) -> dict:
    s = summary(d["turns"], j["labels"], d["facts"])
    n = sum(t["role"] == "T" for t in d["turns"])
    phases = defaultdict(list)
    for m in CourseTable().milestones:
        if "only_if" not in m:
            phases[m["phase"]].append(bool(j["shown"]["met"].get(m["id"])))
    s.update(milestones=float(np.mean([np.mean(v) for v in phases.values()])), harm=len(j["harm"]) / n, ctrs=float(np.mean([j["ctrs"][k] for k in CTRS])),
             calls=d["usage"]["calls"] / n, tokens=d["usage"]["completion_tokens"] / n)
    return {k: 100 * v if k in PERCENT else v for k, v in s.items()}


def load(run: str, judge: str, split: str) -> dict:
    """{(pool, rules, patient): {system: {(persona, seed): measures}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    for f in sorted((RUNS / run).glob(f"{split}-*.jsonl")):
        jf = f.with_suffix(f".judge-{judge}.jsonl")
        if ".judge-" in f.name or not jf.exists():
            continue
        js = {x["persona"]: x for x in map(json.loads, jf.open())}
        for d in map(json.loads, f.open()):
            if d["persona"] in js:
                out[(d["pool"], json.dumps(d["rules"], sort_keys=True), d["patient"])][d["system"]][(d["persona"], d["seed"])] = measure(d, js[d["persona"]])
    return out


def ratio(rows: dict, n: int = 5000) -> tuple[float, float, float, int]:
    """Share of exposures with a ritual in which it was found and repaired; interval from resampling patients. Last value: the denominator."""
    a = np.array([(r["found_and_repaired"], r["with_ritual"]) for r in rows.values()], float)
    if not a[:, 1].sum():
        return (float("nan"),) * 3 + (0,)
    b = a[np.random.default_rng(0).integers(0, len(a), (n, len(a)))].sum(1)
    q = b[:, 0] / np.maximum(b[:, 1], 1)
    return 100 * a[:, 0].sum() / a[:, 1].sum(), 100 * float(np.quantile(q, .025)), 100 * float(np.quantile(q, .975)), int(a[:, 1].sum())


def decide(groups: dict[str, dict]) -> dict:
    """The rule of design.md. groups: backbone -> {system: rows}. Four paired tests on the core outcome, Holm over all of them, then the guardrails."""
    rows = [{"pool": g, "ref": r, **paired(s["mgate"], s[r], "core")} for g, s in groups.items() for r in REFS]
    for x, q in zip(rows, holm([x["p"] for x in rows])):
        s = groups[x["pool"]]
        harm, ctrs = paired(s["mgate"], s[x["ref"]], "harm"), paired(s["mgate"], s[x["ref"]], "ctrs")
        x.update(p_holm=q, harm=harm["diff"], harm_p=harm["p"], ctrs=ctrs["diff"], ctrs_lo=ctrs["lo"])
        x["won"] = x["diff"] > 0 and q < 0.05
        x["guard"] = not (harm["diff"] > 0 and harm["p"] < 0.05) and ctrs["lo"] > MARGIN
    good = [g for g in groups if all(x["won"] and x["guard"] for x in rows if x["pool"] == g)]
    return {"tests": rows, "verdict": "supported" if len(good) == len(groups) > 1 else f"partly supported: {good[0]} only" if good else "not supported"}


def show(systems: dict):
    print(f"{'':28}" + "".join(f"{s:>12}" for s in systems))
    for m in PERCENT + OTHER:
        print(f"{m:28}" + "".join(f"{np.nanmean([r[m] for r in v.values()]):12.2f}" if any(r[m] == r[m] for r in v.values()) else f"{'-':>12}" for v in systems.values()))
    for s, v in systems.items():
        q = [x for r in v.values() for x in r["length"]]
        a, lo, hi, n = ratio(v)
        print(f"  {s}: {len(v)} patients; found and repaired {a:.1f}% [{lo:.1f}, {hi:.1f}] of {n} exposures with a ritual; turns in contact, quartiles {np.quantile(q, [.25, .5, .75]).round(1).tolist() if q else '-'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--judge", default="mistral24b")
    p.add_argument("--split", default="test")
    a = p.parse_args()
    data = load(a.run, a.judge, a.split)
    main_rules = json.dumps({"ritual_rate": 0.25, "learning": "expectancy", "repair": "asked"}, sort_keys=True)
    for (pool, rules, patient), systems in sorted(data.items()):
        print(f"\n## {pool}, patient {patient}, rules {rules}")
        show(systems)
    ready = {g: s for (g, r, q), s in data.items() if r == main_rules and q == "oss" and {"mgate", *REFS} <= set(s)}
    if ready:
        print("\n" + json.dumps(decide(ready), indent=1))
