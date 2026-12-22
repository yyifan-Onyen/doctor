"""Estimators of the RQ2 analyses, with the conventions of GOAL §2.7 and the existing analysis code.

- Per-example values first (case or HealthBench example); with K runs of a row, the per-example run mean.
- 95% CIs: case-level percentile bootstrap, B = 10,000 (hbench.pilot_analysis.boot_ci: resample examples with
  replacement, 2.5 / 97.5 percentiles of the resampled means); paired differences resample the examples common to
  both systems (hbench.pilot_analysis.paired_diff).
- p values: sign-flip permutation test of the per-example differences, two-sided, B = 20,000,
  p = (1 + #{b: |mean(eps_b * d)| >= |mean(d)|}) / (1 + B) (hrsi.gate.sign_flip_p, made two-sided).
- Fixed seeds: every generator comes from hrsi.gate.rng_for(<labels>) (sha256 of the labels), so reruns are identical.
- Holm step-down over the RQ2 confirmatory family (GOAL §4.4: 6 estimands, alpha 0.05).
"""
from __future__ import annotations

import math

import numpy as np

from ..gate import rng_for

B_BOOT = 10_000
B_PERM = 20_000
ALPHA = 0.05


def _clean(values) -> np.ndarray:
    return np.asarray([float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], dtype=float)


def boot_mean(values, *labels, n_boot: int = B_BOOT, clip: bool = False) -> dict | None:
    """Mean with a percentile-bootstrap 95% CI (as hbench.pilot_analysis.boot_ci; clip=True for HealthBench scores)."""
    v = _clean(values)
    if len(v) == 0:
        return None
    rng = rng_for("rq2", "boot", *labels)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    m = float(v.mean())
    if clip:
        means, m = np.clip(means, 0, 1), float(np.clip(m, 0, 1))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": m, "lo": float(lo), "hi": float(hi), "n": int(len(v))}


def sign_flip_p(d, rng: np.random.Generator, n_perm: int = B_PERM) -> float:
    """Two-sided sign-flip permutation p value of mean(d) = 0."""
    d = np.asarray(d, dtype=float)
    if len(d) == 0:
        return 1.0
    obs = abs(d.mean())
    hits = 0
    chunk = 2_000
    for start in range(0, n_perm, chunk):
        m = min(chunk, n_perm - start)
        eps = rng.integers(0, 2, size=(m, len(d)), dtype=np.int8) * 2 - 1
        hits += int(np.sum(np.abs((eps * d).mean(axis=1)) >= obs - 1e-12))
    return (1 + hits) / (1 + n_perm)


def paired_keys(a: dict, b: dict) -> list:
    return sorted(k for k in set(a) & set(b) if a[k] is not None and b[k] is not None)


def paired_diff(a: dict, b: dict, *labels, n_boot: int = B_BOOT, n_perm: int = B_PERM, test: bool = True) -> dict | None:
    """a, b: example -> value. Mean of a - b over the common examples, bootstrap CI and (test=True) two-sided p."""
    keys = paired_keys(a, b)
    if not keys:
        return None
    x = np.array([a[k] for k in keys], dtype=float)
    y = np.array([b[k] for k in keys], dtype=float)
    d = x - y
    rng = rng_for("rq2", "paired", *labels)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    out = {"n": len(keys), "mean_a": float(x.mean()), "mean_b": float(y.mean()), "diff": float(d.mean()),
           "lo": float(lo), "hi": float(hi), "sd_d": float(d.std(ddof=1)) if len(d) > 1 else None}
    if test:
        out["p"] = sign_flip_p(d, rng_for("rq2", "perm", *labels), n_perm)
    return out


def boot_stat(fn, arrays: list, *labels, n_boot: int = B_BOOT) -> dict | None:
    """Percentile CI of a statistic fn(*arrays) that is computed from rows aligned across `arrays` (e.g. a ratio of
    two means over the same examples); rows are resampled jointly."""
    arrays = [np.asarray(a, dtype=float) for a in arrays]
    n = len(arrays[0]) if arrays else 0
    if n == 0:
        return None
    est = fn(*arrays)
    rng = rng_for("rq2", "bootstat", *labels)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(fn(*[a[idx] for a in arrays]))
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if not len(vals) or est is None or not np.isfinite(est):
        return {"est": None if est is None or not np.isfinite(est) else float(est), "lo": None, "hi": None, "n": n,
                "finite_resamples": int(len(vals))}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "n": n, "finite_resamples": int(len(vals))}


def ratio_of_means(num, den):
    d = float(np.mean(den))
    return float(np.mean(num)) / d if abs(d) > 1e-12 else float("nan")


def holm(pvals: dict, alpha: float = ALPHA) -> dict:
    """Holm step-down: name -> {"p", "p_holm", "reject"}; None p values are treated as 1."""
    names = sorted(pvals, key=lambda k: (1.0 if pvals[k] is None else pvals[k], k))
    m = len(names)
    out, running = {}, 0.0
    for i, k in enumerate(names):
        p = 1.0 if pvals[k] is None else float(pvals[k])
        running = max(running, min(1.0, (m - i) * p))
        out[k] = {"p": p, "p_holm": running, "reject": running < alpha}
    return out


def kendall_tau(a: list, b: list) -> float | None:
    """Kendall tau-b of two score lists over the same systems."""
    from scipy import stats

    if len(a) < 2:
        return None
    t = stats.kendalltau(a, b).statistic
    return None if t is None or math.isnan(t) else float(t)


def ranks(means: dict) -> dict:
    order = sorted(means, key=lambda s: (-means[s], s))
    return {s: i + 1 for i, s in enumerate(order)}


def within_fe(blocks: list, n_sys: int):
    """Item fixed-effects OLS by blocks: blocks = [(y (n_i,), X (n_i, p))] per item, already within-demeaned.
    Returns per-block X'X and X'y so that bootstrap resamples only sum blocks."""
    xtx = np.stack([X.T @ X for _, X in blocks])
    xty = np.stack([X.T @ y for y, X in blocks])
    return xtx, xty


def fe_solve(xtx: np.ndarray, xty: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray | None:
    if weights is not None:
        A = np.tensordot(weights, xtx, axes=1)
        b = np.tensordot(weights, xty, axes=1)
    else:
        A, b = xtx.sum(axis=0), xty.sum(axis=0)
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
