"""Pilot P2 comparison of H1 and H0 on the calibration set (GOAL §4.1): paired differences under stack L (hrsi rollout
records) and stack O (hbench grades of the same harnesses). Read-only on its inputs.

  python -m hrsi.pilot_p2 --bench maque --l-h0 A.jsonl --l-h1 B.jsonl [--o-h0 GRADE_DIR --o-h1 GRADE_DIR] --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from hbench import core

from . import gate, rollout

L_METRICS = {"maque": ["u", "u_half", "p_true", "correct", "cov_sel", "hit_rate", "multi_q", "n_questions", "turn_fail_rate",
                       "failed", "adherence", "coherence", "clarity", "empathy"],
             "healthbench": ["u", "s", "axis_accuracy", "neg_hit_rate", "failed", "chars"]}


def paired_stats(a: dict, b: dict, name: str) -> dict | None:
    x, y, keys = gate.paired(a, b)
    if not len(keys):
        return None
    d = x - y
    rng = gate.rng_for("p2", name)
    idx = rng.integers(0, len(d), size=(10_000, len(d)))
    means = d[idx].mean(axis=1)
    p_two = min(1.0, 2 * min(gate.sign_flip_p(d, gate.rng_for("p2+", name)), gate.sign_flip_p(-d, gate.rng_for("p2-", name))))
    return {"n": int(len(d)), "h1": float(x.mean()), "h0": float(y.mean()), "diff": float(d.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "p_two_sided": p_two}


def l_compare(bench: str, h0_path: str, h1_path: str) -> dict:
    a = [r for r in core.read_jsonl(h1_path) if r.get("status") == "ok"]
    b = [r for r in core.read_jsonl(h0_path) if r.get("status") == "ok"]
    out = {}
    for m in L_METRICS[bench]:
        st = paired_stats(rollout.per_item(a, m), rollout.per_item(b, m), "L:" + m)
        if st:
            out[m] = st
    return out


def o_values(bench: str, grade_dir: str) -> dict:
    """item -> metric -> value from an hbench grade run (stack O)."""
    out = {}
    for g in core.latest_records(Path(grade_dir) / "grades.jsonl").values():
        if g.get("status") != "ok":
            continue
        if bench == "maque":
            sc = g["scores"]
            out[str(g["id"])] = {"accuracy": sc["task_success"]["accuracy"], "coverage": sc["info_quality"]["coverage"],
                                 "relevance": sc["info_quality"]["relevance"], "adherence": sc["dialog_manage"]["adherence"],
                                 "coherence": sc["dialog_manage"]["coherence"], "clarity": sc["experience"]["clarity"],
                                 "empathy": sc["experience"]["empathy"], "questions": sc["efficiency"]["question_num"]}
        else:
            out[str(g["id"])] = {"score": g["score"]}
    return out


def o_compare(bench: str, h0_dir: str, h1_dir: str) -> dict:
    a, b = o_values(bench, h1_dir), o_values(bench, h0_dir)
    names = sorted({k for v in list(a.values()) + list(b.values()) for k in v})
    out = {}
    for m in names:
        st = paired_stats({i: v[m] for i, v in a.items() if v.get(m) is not None},
                          {i: v[m] for i, v in b.items() if v.get(m) is not None}, "O:" + m)
        if st:
            out[m] = st
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hrsi.pilot_p2")
    ap.add_argument("--bench", required=True, choices=("maque", "healthbench"))
    ap.add_argument("--l-h0", required=True)
    ap.add_argument("--l-h1", required=True)
    ap.add_argument("--o-h0")
    ap.add_argument("--o-h1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = {"bench": args.bench, "computed_at": core.now_iso(), "inputs": vars(args), "L": l_compare(args.bench, args.l_h0, args.l_h1)}
    if args.o_h0 and args.o_h1:
        res["O"] = o_compare(args.bench, args.o_h0, args.o_h1)
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
