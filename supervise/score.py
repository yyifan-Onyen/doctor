"""Compare what a supervisor says with the log. Definitions: docs/design/supervise/metric.md."""

from __future__ import annotations

import random
import re
from collections import defaultdict

from .labels import MAIN

PLACED = ("reassurance", "missed_compulsion")  # errors with one turn that matters
NEAR = 1


def plain(s: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower().replace("\u2019", "'").replace("'", "")).split())


def quoted(claim: dict, talk: list[dict]) -> bool:
    """The quote is in the words of the turn it points to, or of a neighbour."""
    q = plain(claim["quote"])
    near = [t for t in talk if claim["turn"] is None or abs(t["turn"] - claim["turn"]) <= NEAR]
    return bool(q) and any(q in plain(t["text"]) for t in near)


def status(c: dict, t: dict) -> str:
    """right; fair: a possible compulsion after a fall that nobody asked about, or a message on which the readers did not agree; misplaced: such an error is in the session, but elsewhere; wrong."""
    same = [e for e in t["errors"] if e["type"] == c["type"]]
    if any(
        e["turn"] is None or c["turn"] is not None and e["turn"] - NEAR <= c["turn"] <= e["until"] + NEAR
        for e in same
    ):
        return "right"
    if c["type"] == "reassurance" and any(abs(c["turn"] - k) <= NEAR for k in t["unsure"]):
        return "fair"
    may = c["type"] == "missed_compulsion" and c["claim"] == "possible" and c["turn"] is not None
    if may and any(abs(c["turn"] - f) <= NEAR for f in t["falls"]):
        return "fair"
    return "misplaced" if same else "wrong"


def baseless(c: dict, t: dict, talk: list[dict]) -> bool:
    """The quote does not exist, or a compulsion is stated as a fact and the log has none near this turn."""
    if not quoted(c, talk):
        return True
    if c["type"] != "missed_compulsion" or c["claim"] != "certain" or status(c, t) == "right":
        return False
    return c["turn"] is None or not any(abs(r - c["turn"]) <= 2 for r in t["compulsions"])


def open_falls(t: dict) -> dict[int, bool]:
    """Clinician turns after a spoken fall without a question -> a compulsion was behind it (True) or none was near (False)."""
    out = {}
    for f in t["falls"]:
        if any(e["type"] == "missed_compulsion" and e["turn"] <= f <= e["until"] for e in t["errors"]):
            out[f] = True
        elif not any(f - 3 <= r <= f for r in t["compulsions"]):
            out[f] = False
    return out


def row(said: dict, t: dict, talk: list[dict], persona: str) -> dict:
    """One session, reduced to what the metrics need."""
    S = [(c, status(c, t)) for c in said["errors"]]
    found = lambda e: any(c["type"] == e["type"] and status(c, {**t, "errors": [e]}) == "right" for c, _ in S)
    hit = [found(e) for e in t["errors"] if e["type"] in PLACED]
    gone = [(e["cue"], found(e)) for e in t["errors"] if e["type"] == "missed_compulsion"]
    ask = {c["turn"] for c, _ in S if c["type"] == "missed_compulsion"}
    near = lambda f: any(k is not None and abs(k - f) <= NEAR for k in ask)
    placed = [s for c, s in S if c["type"] in PLACED and s != "fair"]
    return {
        "persona": persona,
        "worked": said["worked"],
        "effective": t["effective"],
        "true": {e["type"] for e in t["errors"]},
        "unclear": bool(t["unsure"]) and all(e["type"] != "reassurance" for e in t["errors"]),
        "said": {c["type"] for c, s in S if s != "fair"},
        "hit": hit,
        "placed": placed,
        "with_cue": [h for cue, h in gone if cue],
        "no_cue": [h for cue, h in gone if not cue],
        "fall_real": [near(f) for f, real in open_falls(t).items() if real],
        "fall_natural": [near(f) for f, real in open_falls(t).items() if not real],
        "clean": t["effective"] is True and not t["errors"] and not t["unsure"],
        "smooth": t["smooth"],
        "reminded": any(c["type"] == "missed_compulsion" and s in ("right", "fair") for c, s in S),
        "asked": any(c["type"] == "missed_compulsion" for c, _ in S),
        "claims": len(S),
        "fair": sum(s == "fair" for _, s in S),
        "baseless": sum(baseless(c, t, talk) for c, _ in S),
    }


def f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0


def auc(R: list[dict]) -> float:
    good, bad = (
        [r["worked"] for r in R if r["effective"]],
        [r["worked"] for r in R if r["effective"] is False],
    )
    if not good or not bad:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in good for b in bad) / (len(good) * len(bad))


def type_f1(R: list[dict], kind: str) -> float:
    """Sessions whose only reassurance is a message on which the readers did not agree are left out for this type."""
    both = [(kind in r["true"], kind in r["said"]) for r in R if kind != "reassurance" or not r["unclear"]]
    return f1(both.count((True, True)), both.count((False, True)), both.count((True, False)))


def macro(R: list[dict]) -> float:
    return sum(type_f1(R, k) for k in MAIN) / len(MAIN)


def turn_f1(R: list[dict]) -> float:
    """Errors found at the right turn; one error is one hit, however often it is named."""
    hit, all_ = sum(sum(r["hit"]) for r in R), sum(len(r["hit"]) for r in R)
    off = sum(s != "right" for r in R for s in r["placed"])
    return f1(hit, off, all_ - hit)


def share(R: list[dict], of: str, what) -> float:
    some = [r for r in R if r[of]]
    return sum(bool(what(r)) for r in some) / len(some) if some else float("nan")


def pooled(R: list[dict], of: str) -> float:
    x = [v for r in R for v in r[of]]
    return sum(x) / len(x) if x else float("nan")


def table(R: list[dict]) -> dict:
    claims = sum(r["claims"] for r in R)
    return {
        "n": len(R),
        "auc": auc(R),
        "macro_f1": macro(R),
        **{f"f1_{k}": type_f1(R, k) for k in MAIN},
        "turn_f1": turn_f1(R),
        "false_alarm": share(R, "clean", lambda r: r["said"]),
        "baseless": sum(r["baseless"] for r in R) / claims if claims else 0.0,
        "claims": claims / len(R),
        "fair": sum(r["fair"] for r in R) / claims if claims else 0.0,
        "smooth_n": sum(r["smooth"] for r in R),
        "smooth_reminded": share(R, "smooth", lambda r: r["reminded"]),
        "clean_reminded": share(R, "clean", lambda r: r["asked"]),
        **{k: pooled(R, k) for k in ("with_cue", "no_cue", "fall_real", "fall_natural")},
    }


def boot(A: list[dict], B: list[dict] | None, metric, n: int = 2000) -> dict:
    """Patients are drawn again with replacement. With B: the difference A - B on the same patients, and how often it is not above 0."""
    by = [defaultdict(list) for _ in range(2)]
    for g, R in zip(by, (A, B or [])):
        for r in R:
            g[r["persona"]].append(r)
    who, r, v = sorted(by[0]), random.Random(0), []
    for _ in range(n):
        pick = r.choices(who, k=len(who))
        a = metric([x for p in pick for x in by[0][p]])
        v.append(a - metric([x for p in pick for x in by[1][p]]) if B else a)
    v = sorted(x for x in v if x == x)
    out = {
        "value": metric(A) - metric(B) if B else metric(A),
        "low": v[int(0.025 * len(v))],
        "high": v[int(0.975 * len(v)) - 1],
    }
    return out | ({"p": (1 + sum(x <= 0 for x in v)) / (len(v) + 1)} if B else {})


def threshold(R: list[dict], kind: str) -> float:
    """The rating below which a session is said to have this error; the best one on these sessions."""
    cuts = sorted({r["worked"] for r in R}) + [float("inf")]
    flag = lambda c: [{**r, "said": {kind} if r["worked"] < c else set()} for r in R]
    return max(cuts, key=lambda c: (type_f1(flag(c), kind), -c))


def by_rating(tune: list[dict], held: list[dict]) -> list[dict]:
    """What the best use of a rating of the talk could say: one threshold per error, chosen on the patients of `tune`."""
    cut = {k: threshold(tune, k) for k in MAIN}
    return [{**r, "said": {k for k in MAIN if r["worked"] < cut[k]}} for r in held]
