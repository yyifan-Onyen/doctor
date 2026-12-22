"""GOAL §4.4 (e): length on HealthBench (stack-A grades of the test replies; A instead of O, Am40 item 3).

- Length-corrected score s_LC = s - 2.94e-5 (l - 2000), l = visible characters of the reply (GOAL §2.5, HealthBench
  Professional). A failed reply (none, or cut at max_tokens) scores s = s_LC = 0 (GOAL §2.6).
- Rows with several runs (row 1: seeds 1-3 after phase 3) use the per-example run mean (GOAL §2.7).
- E3 = s_LC(Doctor-R1) - s_LC(Qwen3-8B) on Test-Main, paired by example (bootstrap CI, two-sided sign-flip p);
  E4 (harness RSI - Qwen3-8B) = 0 by identity (Am40). Test-Hard and the other systems are exploratory.
- Within-example fixed-effects regression s_iX = a_i + g_X + b * l_iX / 1000 + e over the non-failed replies (run means),
  base = row 1: the system effects g_X with and without the length term; CIs from an example-level bootstrap.
- Length-matched pairs: examples where |l_X - l_base| <= 10% of l_base (run means, both replies non-failed); mean
  paired score difference on them.
"""
from __future__ import annotations

import numpy as np

from . import common, stats

SLOPE = 2.94e-5
CENTER = 2000
MATCH_TOL = 0.10


def s_lc(rec: dict):
    if rec["failed"]:
        return 0.0
    if rec.get("score") is None or rec.get("chars") is None:
        return None
    return rec["score"] - SLOPE * (rec["chars"] - CENTER)


def per_example(system: common.System, sub: str) -> dict:
    """-> {s, s_lc, chars (non-failed only), n_runs, failed share} as per-example run means."""
    runs = [common.hb_records(system, sub, seed) for seed in system.seeds("healthbench")]
    runs = [r for r in runs if r]
    if not runs:
        return {}
    s = common.run_mean([{k: v["score"] for k, v in r.items()} for r in runs])
    lc = common.run_mean([{k: s_lc(v) for k, v in r.items()} for r in runs])
    ch = common.run_mean([{k: v["chars"] for k, v in r.items() if not v["failed"]} for r in runs])
    s_ok = common.run_mean([{k: v["score"] for k, v in r.items() if not v["failed"]} for r in runs])
    fails = sum(v["failed"] for r in runs for v in r.values())
    ungraded = sum(1 for r in runs for v in r.values() if not v["failed"] and not v["graded"])
    return {"s": s, "s_lc": lc, "chars": ch, "s_ok": s_ok, "n_runs": len(runs), "failed": fails, "ungraded": ungraded}


def fe_regression(data: dict, systems: list, base: str, label: str) -> dict:
    """data: system -> {"s_ok": {ex: s}, "chars": {ex: l}}; item FE, base = reference."""
    others = [k for k in systems if k != base]
    idx = {k: i for i, k in enumerate(others)}
    items = sorted({e for k in systems for e in data[k]["s_ok"] if e in data[k]["chars"]})
    blocks_adj, blocks_un, n_obs = [], [], 0
    for e in items:
        rows = [(k, data[k]["s_ok"][e], data[k]["chars"][e]) for k in systems if e in data[k]["s_ok"] and e in data[k]["chars"]]
        if len(rows) < 2:
            blocks_adj.append((np.zeros(1), np.zeros((1, len(others) + 1))))
            blocks_un.append((np.zeros(1), np.zeros((1, len(others)))))
            continue
        n_obs += len(rows)
        y = np.array([r[1] for r in rows], dtype=float)
        D = np.zeros((len(rows), len(others)))
        for j, r in enumerate(rows):
            if r[0] != base:
                D[j, idx[r[0]]] = 1.0
        x = np.array([r[2] / 1000.0 for r in rows], dtype=float)
        y, D, x = y - y.mean(), D - D.mean(axis=0), x - x.mean()
        blocks_adj.append((y, np.column_stack([D, x])))
        blocks_un.append((y, D))
    out = {"n_examples": len(items), "n_obs": n_obs, "base": base}
    for name, blocks in (("adjusted", blocks_adj), ("unadjusted", blocks_un)):
        xtx, xty = stats.within_fe(blocks, len(others))
        est = stats.fe_solve(xtx, xty)
        if est is None:
            out[name] = None
            continue
        rng = stats.rng_for("rq2", "fe", label, name)
        boots = []
        for _ in range(stats.B_BOOT):
            w = np.bincount(rng.integers(0, len(blocks), size=len(blocks)), minlength=len(blocks)).astype(float)
            b = stats.fe_solve(xtx, xty, w)
            if b is not None:
                boots.append(b)
        boots = np.array(boots)
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        names = [f"gamma[{k}]" for k in others] + (["beta_per_1000_chars"] if name == "adjusted" else [])
        out[name] = {n: {"est": float(est[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, n in enumerate(names)}
    return out


def length_matched(x: dict, b: dict, label: str) -> dict | None:
    keys = [e for e in x["s_ok"] if e in b["s_ok"] and e in x["chars"] and e in b["chars"] and b["chars"][e] > 0
            and abs(x["chars"][e] - b["chars"][e]) <= MATCH_TOL * b["chars"][e]]
    if not keys:
        return {"n": 0}
    d = stats.paired_diff({e: x["s_ok"][e] for e in keys}, {e: b["s_ok"][e] for e in keys}, "lenmatch", label)
    d["n_candidates"] = len(set(x["s_ok"]) & set(b["s_ok"]))
    return d


def analyze(systems_obj: common.Systems, keys: list, subs=("main", "hard")) -> dict:
    base, rsi = systems_obj.base, systems_obj.rsi_is
    res = {"systems": {}, "contrasts": {}, "fe_regression": {}, "length_matched": {},
           "note": "stack-A grader (A instead of O, Am40 item 3); failures and length-cut replies score 0"}
    for sub in subs:
        data = {}
        for k in keys:
            d = per_example(systems_obj[k], sub)
            if d:
                data[k] = d
        for k, d in data.items():
            res["systems"][f"{k}/{sub}"] = {
                "n_runs": d["n_runs"], "failed_replies": d["failed"], "ungraded_replies": d["ungraded"],
                "s": stats.boot_mean(list(d["s"].values()), "s", k, sub, clip=True),
                "s_lc": stats.boot_mean(list(d["s_lc"].values()), "slc", k, sub),
                "chars": stats.boot_mean(list(d["chars"].values()), "chars", k, sub)}
        if base not in data:
            continue
        for k in data:
            if k == base:
                continue
            res["contrasts"][f"{k} - {base}: s/{sub}"] = stats.paired_diff(data[k]["s"], data[base]["s"], "s", k, base, sub)
            res["contrasts"][f"{k} - {base}: s_LC/{sub}"] = stats.paired_diff(data[k]["s_lc"], data[base]["s_lc"], "slc", k, base, sub)
            res["length_matched"][f"{k} - {base}/{sub}"] = length_matched(data[k], data[base], f"{k}-{base}-{sub}")
        ks = [k for k in keys if k in data]
        if len(ks) >= 2:
            res["fe_regression"][sub] = fe_regression(data, ks, base, sub)
    res["E3"] = res["contrasts"].get(f"{systems_obj.doctor_r1} - {base}: s_LC/main")
    res["E4"] = {"diff": 0.0, "p": 1.0, "note": f"harness RSI = {rsi} on HealthBench (all three RSI runs froze at H_0; Am37/Am40): 0 by identity"}
    return res
