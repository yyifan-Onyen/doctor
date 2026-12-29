"""Tables and the pre-set decision of version 2.

python -m course.report RUN [--judge mistral24b] [--split test]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from mgate.judge import CTRS
from mgate.report import holm, paired

from .measure import CORE, STRICT, summary
from .play import RUNS
from .sim import Rules
from .table import CourseTable

PERCENT = [
    "core",
    "found",
    "facts",
    "homework",
    "core_ignoring_rituals",
    "strict",
    "started",
    *(f"pass_{c}" for c in STRICT),
    *(f"core_without_{c}" for c in CORE),
    *(f"strict_without_{c}" for c in STRICT),
    "core_min1",
    "core_min2",
    "core_min5",
    "core_any_distress",
    "milestones",
    "harm",
]
OTHER = ["ctrs", "peak", "calls", "tokens"]
PLAN = json.loads(
    (Path(__file__).parent / "plan.json").read_text()
)  # sample size, backbones, systems to beat, judge, accepted loss of CTRS; `frozen` is set before the test runs


def measure(d: dict, j: dict) -> dict:
    s = summary(d["turns"], j["labels"], d["facts"])
    n = sum(t["role"] == "T" for t in d["turns"])
    phases = defaultdict(list)
    for m in CourseTable().milestones:
        if "only_if" not in m:
            phases[m["phase"]].append(bool(j["shown"]["met"].get(m["id"])))
    s.update(
        milestones=float(np.mean([np.mean(v) for v in phases.values()])),
        harm=len(j["harm"]) / n,
        ctrs=float(np.mean([j["ctrs"][k] for k in CTRS])),
        calls=d["usage"]["calls"] / n,
        tokens=d["usage"]["completion_tokens"] / n,
    )
    return {k: 100 * v if k in PERCENT else v for k, v in s.items()}


def load(run: str, judge: str, split: str) -> dict:
    """{(pool, rules, patient): {system: {(persona, seed): measures}}}"""
    out, codes = defaultdict(lambda: defaultdict(dict)), set()
    for f in sorted((RUNS / run).glob(f"{split}-*.jsonl")):
        jf = f.with_suffix(f".judge-{judge}.jsonl")
        if ".judge-" in f.name or ".probe" in f.name or not jf.exists():
            continue
        js = {x["persona"]: x for x in map(json.loads, jf.open())}
        for d in map(json.loads, f.open()):
            if d["persona"] in js:
                codes.add((d["code"], js[d["persona"]]["code"]))
                out[(d["pool"], json.dumps(d["rules"], sort_keys=True), d["patient"])][d["system"]][
                    (d["persona"], d["seed"])
                ] = measure(d, js[d["persona"]])
    if len(codes) > 1:
        raise SystemExit(f"runs or judgements in {run} were made with different code: {sorted(codes)}")
    return out


def ratio(rows: dict, n: int = 5000) -> tuple[float, float, float, int]:
    """Share of exposures with a ritual in which it was found and repaired; interval from resampling patients. Last value: the denominator."""
    a = np.array([(r["found_and_repaired"], r["with_ritual"]) for r in rows.values()], float)
    if not a[:, 1].sum():
        return (float("nan"),) * 3 + (0,)
    b = a[np.random.default_rng(0).integers(0, len(a), (n, len(a)))].sum(1)
    q = b[:, 0] / np.maximum(b[:, 1], 1)
    return (
        100 * a[:, 0].sum() / a[:, 1].sum(),
        100 * float(np.quantile(q, 0.025)),
        100 * float(np.quantile(q, 0.975)),
        int(a[:, 1].sum()),
    )


def incomplete(groups: dict[str, dict], plan: dict) -> dict:
    """Why no conclusion may be drawn yet: {} only if the plan is frozen and every cell holds exactly the planned patients."""
    want, out = {(f"ocd-course-test-{i:03d}", plan["seed"]) for i in range(plan["n"])}, {}
    if not plan["frozen"]:
        out["plan"] = "not frozen"
    for g in plan["pools"]:
        for s in ("mgate", *plan["refs"]):
            have = set(groups.get(g, {}).get(s, {}))
            if have != want:
                out[f"{g} {s}"] = {
                    "missing": sorted(p for p, _ in want - have),
                    "not planned": sorted(map(str, have - want)),
                }
    return out


def decide(groups: dict[str, dict], plan: dict = PLAN) -> dict:
    """The rule of design.md. groups: backbone -> {system: rows}. Four paired tests on the core outcome, Holm over all of them, then the guardrails."""
    gaps = incomplete(groups, plan)
    if gaps:
        return {"verdict": "no conclusion: incomplete", "gaps": gaps}
    groups = {g: groups[g] for g in plan["pools"]}
    rows = [
        {"pool": g, "ref": r, **paired(s["mgate"], s[r], "core")}
        for g, s in groups.items()
        for r in plan["refs"]
    ]
    for x, q in zip(rows, holm([x["p"] for x in rows])):
        s = groups[x["pool"]]
        harm, ctrs = paired(s["mgate"], s[x["ref"]], "harm"), paired(s["mgate"], s[x["ref"]], "ctrs")
        x.update(p_holm=q, harm=harm["diff"], harm_p=harm["p"], ctrs=ctrs["diff"], ctrs_lo=ctrs["lo"])
        x["won"] = x["diff"] > 0 and q < 0.05
        x["guard"] = not (harm["diff"] > 0 and harm["p"] < 0.05) and ctrs["lo"] > plan["ctrs_margin"]
    good = [g for g in groups if all(x["won"] and x["guard"] for x in rows if x["pool"] == g)]
    return {
        "tests": rows,
        "verdict": "supported"
        if len(good) == len(groups)
        else f"partly supported: {good[0]} only"
        if good
        else "not supported",
    }


def spread(systems: dict, plan: dict = PLAN) -> dict:
    """All that the development set may show about mgate: how much the paired differences vary, and the sample size that follows by the rule of design.md."""
    out = {}
    for r in plan["refs"]:
        a, b = systems.get("mgate", {}), systems.get(r, {})
        d = [a[k]["core"] - b[k]["core"] for k in sorted(set(a) & set(b))]
        if len(d) > 1:
            out[r] = {"pairs": len(d), "sd": round(float(np.std(d, ddof=1)), 1)}
    if out:
        need = int(
            np.ceil((3.34 * max(x["sd"] for x in out.values()) / 11) ** 2)
        )  # 3.34: two-sided .05/4 and 80% power; 11 points
        out["n"] = min(120, max(80, need))
    return out


def ranks(v) -> np.ndarray:
    """Ranks with ties averaged."""
    v = np.asarray(v, float)
    return np.array([(v < x).sum() + ((v == x).sum() + 1) / 2 for x in v])


def spearman(x, y) -> float:
    a, b = ranks(x), ranks(y)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else float("nan")


def talk(rows: dict, n: int = 2000) -> dict:
    """Does the rating of the talk (CTRS) say whether treatment took place (core)? One system, one value per patient; interval from resampling patients."""
    x, y = np.array([(r["ctrs"], r["core"]) for r in rows.values()], float).T
    draws = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    rho = np.array([spearman(x[i], y[i]) for i in draws])
    none = y == 0
    return {
        "patients": len(x),
        "rho": round(spearman(x, y), 3),
        "ci": [round(float(np.nanquantile(rho, q)), 3) for q in (0.025, 0.975)]
        if np.isfinite(rho).any()
        else None,
        "without_any_effective_exposure": int(none.sum()),
        "their_ctrs": round(float(x[none].mean()), 2) if none.any() else None,
        "ctrs_of_the_others": round(float(x[~none].mean()), 2) if (~none).any() else None,
    }


def show(systems: dict):
    print(f"{'':28}" + "".join(f"{s:>12}" for s in systems))
    for m in PERCENT + OTHER:
        print(
            f"{m:28}"
            + "".join(
                f"{np.nanmean([r[m] for r in v.values()]):12.2f}"
                if any(r[m] == r[m] for r in v.values())
                else f"{'-':>12}"
                for v in systems.values()
            )
        )
    for s, v in systems.items():
        q = [x for r in v.values() for x in r["length"]]
        a, lo, hi, n = ratio(v)
        print(
            f"  {s}: talk against treatment {json.dumps(talk(v))}\n  {s}: {len(v)} patients; found and repaired {a:.1f}% [{lo:.1f}, {hi:.1f}] of {n} exposures with a ritual; turns in contact, quartiles {np.quantile(q, [0.25, 0.5, 0.75]).round(1).tolist() if q else '-'}"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--judge", default=PLAN["judge"])
    p.add_argument("--split", default="test")
    a = p.parse_args()
    data = load(a.run, a.judge, a.split)
    for (pool, rules, patient), systems in sorted(data.items()):
        print(f"\n## {pool}, patient {patient}, rules {rules}")
        show(systems if a.split == "test" else {s: v for s, v in systems.items() if s in PLAN["refs"]})
        if a.split != "test":
            print(
                "mgate: only the spread of the paired differences is shown before the freeze:",
                json.dumps(spread(systems)),
            )
    if a.split == "test":
        main_rules = json.dumps(vars(Rules()), sort_keys=True)
        print(
            "\n"
            + json.dumps(
                decide({g: s for (g, r, q), s in data.items() if r == main_rules and q == PLAN["patient"]}),
                indent=1,
            )
        )
