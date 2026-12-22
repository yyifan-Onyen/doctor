"""Two-stage paired acceptance gate (GOAL §3.5).

d_i = u_i(H') - u_i(H_t) per item (mean over the item's rollouts), d_bar their mean.
One-sided sign-flip permutation test: p = (1 + #{b: d_bar^(b) >= d_bar}) / (1 + B), B = 20,000, eps_i = +-1 equiprobable,
RNG seeded by (iteration seed, round, stage).
  screening     shortlist candidates with d_bar > 0 and p < 0.20; the best d_bar goes to confirmation
  confirmation  fresh batch; accept iff p < 0.05 and d_bar >= delta = 0.01 and every guard passes non-inferiority:
                paired bootstrap (B = 5,000) one-sided 95% bound of the mean difference; higher-is-better guards need
                lower bound > -m_g, lower-is-better guards need upper bound < m_g.
"""
from __future__ import annotations

import hashlib

import numpy as np

B_PERM = 20_000
B_BOOT = 5_000
P_SCREEN = 0.20
P_CONFIRM = 0.05
DELTA = 0.01


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:16], 16))


def paired(a: dict, b: dict) -> tuple:
    """Aligned arrays of the items present in both (a = candidate, b = current)."""
    keys = sorted(set(a) & set(b))
    return np.array([a[k] for k in keys], dtype=float), np.array([b[k] for k in keys], dtype=float), keys


def sign_flip_p(d: np.ndarray, rng: np.random.Generator, n_perm: int = B_PERM) -> float:
    if len(d) == 0:
        return 1.0
    obs = d.mean()
    hits = 0
    chunk = 2_000
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        eps = rng.integers(0, 2, size=(m, len(d)), dtype=np.int8) * 2 - 1
        hits += int(np.sum((eps * d).mean(axis=1) >= obs - 1e-12))
    return (1 + hits) / (1 + n_perm)


def test(cand: dict, cur: dict, rng: np.random.Generator) -> dict:
    x, y, keys = paired(cand, cur)
    d = x - y
    return {"n": int(len(d)), "d_bar": float(d.mean()) if len(d) else 0.0, "p": sign_flip_p(d, rng),
            "mean_cand": float(x.mean()) if len(x) else None, "mean_cur": float(y.mean()) if len(y) else None,
            "sd_d": float(d.std(ddof=1)) if len(d) > 1 else None}


def bootstrap_bound(d: np.ndarray, direction: str, rng: np.random.Generator, n_boot: int = B_BOOT) -> float:
    """One-sided 95% bound of mean(d): the 5th percentile (higher is better) or the 95th (lower is better)."""
    if len(d) == 0:
        return float("nan")
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 5 if direction == "higher" else 95))


def guards(cand_metrics: dict, cur_metrics: dict, spec: list, rng: np.random.Generator) -> list:
    """spec: [(name, direction, margin)]; *_metrics: name -> {item: value}."""
    out = []
    for name, direction, margin in spec:
        x, y, _ = paired(cand_metrics.get(name) or {}, cur_metrics.get(name) or {})
        d = x - y
        if len(d) == 0:
            out.append({"metric": name, "direction": direction, "margin": margin, "n": 0, "pass": True, "note": "no paired values"})
            continue
        bound = bootstrap_bound(d, direction, rng)
        ok = bound > -margin if direction == "higher" else bound < margin
        out.append({"metric": name, "direction": direction, "margin": margin, "n": int(len(d)), "mean_diff": float(d.mean()),
                    "bound": bound, "pass": bool(ok), "mean_cand": float(x.mean()), "mean_cur": float(y.mean())})
    return out


def screen(cands: dict, cur: dict, seed: int, rnd: int) -> dict:
    """cands: name -> {item: u}; returns per-candidate tests and the chosen candidate (or None)."""
    res = {}
    for name in sorted(cands):
        res[name] = test(cands[name], cur, rng_for(seed, rnd, "screen", name))
        res[name]["shortlisted"] = res[name]["d_bar"] > 0 and res[name]["p"] < P_SCREEN
    short = [n for n in res if res[n]["shortlisted"]]
    best = max(short, key=lambda n: res[n]["d_bar"]) if short else None
    best_any = max(res, key=lambda n: res[n]["d_bar"]) if res else None
    return {"tests": res, "chosen": best, "best_any": best_any}


def confirm(cand_u: dict, cur_u: dict, cand_metrics: dict, cur_metrics: dict, spec: list, seed: int, rnd: int) -> dict:
    t = test(cand_u, cur_u, rng_for(seed, rnd, "confirm"))
    g = guards(cand_metrics, cur_metrics, spec, rng_for(seed, rnd, "guards"))
    reasons = []
    if not t["p"] < P_CONFIRM:
        reasons.append(f"p {t['p']:.4f} >= {P_CONFIRM}")
    if not t["d_bar"] >= DELTA:
        reasons.append(f"d_bar {t['d_bar']:.4f} < {DELTA}")
    reasons += [f"guard {x['metric']} failed (bound {x['bound']:.4f}, margin {x['margin']})" for x in g if not x["pass"]]
    return {"test": t, "guards": g, "accept": not reasons, "reasons": reasons}
