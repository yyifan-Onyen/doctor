"""Pilot decision D1 (GOAL §4.1): is the stack-L iteration signal usable? Read-only on the P1 outputs.

MAQuE (official pilot dialogues mq-off-*, judged by stack O): per case,
  agreement = L reader argmax (Qwen3-14B option logprobs, both orders) == GPT-5 diagnosis       require >= 0.70
  Pearson(cov_sel from the patient's selection log, official coverage by gpt-4o-mini)            require >= 0.6
HealthBench (pilot generations hb-*): per example Pearson(L grader score at T 0, GPT-4.1 score)  require >= 0.5
  and the L grader's meta-evaluation MF1 (hrsi/meta_eval.py)                                     require >= 0.62

  python -m hrsi.pilot_d1 [--meta META.jsonl] [--out runs/hrsi/pilot/d1/d1.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

from hbench import core

PILOT = core.RAID / "runs" / "hbench" / "pilot"
D1 = core.RAID / "runs" / "hrsi" / "pilot" / "d1"
MQ_SYSTEMS = ("q8b", "q8b-hw", "r1")
HB_SYSTEMS = ("q8b", "q8b-hw", "r1")
THRESH = {"agreement": 0.70, "cov_pearson": 0.6, "hb_pearson": 0.5, "mf1": 0.62}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def gpt5_choice(diag: str, choices: list) -> str | None:
    """Map GPT-5's diagnosis text to a candidate (exact after normalisation, else the unique candidate contained in it)."""
    d = norm(diag)
    by = {norm(c): c for c in choices}
    if d in by:
        return by[d]
    hits = [c for n, c in by.items() if n and (n in d or d in n)]
    return hits[0] if len(hits) == 1 else None


def pearson(x, y) -> float | None:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def maque(reader_suffix: str = "reader") -> dict:
    out = {"reader_files": f"mq-off-*.{reader_suffix}.jsonl", "systems": {}}
    allx, ally, agree = [], [], []
    for s in MQ_SYSTEMS:
        grades = {str(g["id"]): g for g in core.read_jsonl(PILOT / f"mq-off-{s}" / "grades.jsonl") if g.get("status") == "ok"}
        gens = {str(g["id"]): g for g in core.read_jsonl(PILOT / f"mq-off-{s}" / "generations.jsonl") if g.get("status") == "ok"}
        reader = {str(r["id"]): r for r in core.read_jsonl(D1 / f"mq-off-{s}.{reader_suffix}.jsonl") if r.get("status") == "ok"}
        ag, unmapped, cx, cy = [], 0, [], []
        for cid, g in grades.items():
            r = reader.get(cid)
            if not r:
                continue
            ts = g["details"]["task_success"]
            diags = ts.get("diagnosis") or []
            choice = gpt5_choice(diags[-1]["diagnosis"] if diags else "", gens[cid]["choices"]) if cid in gens else None
            if choice is None:
                unmapped += 1
                ag.append(0)  # an unmappable GPT-5 answer counts as disagreement
            else:
                ag.append(int(choice == r["argmax"]))
            cov = (g["scores"].get("info_quality") or {}).get("coverage")
            if cov is not None and r.get("cov_sel") is not None:
                cx.append(r["cov_sel"])
                cy.append(cov)
        out["systems"][s] = {"n": len(ag), "agreement": float(np.mean(ag)) if ag else None, "gpt5_unmapped": unmapped,
                             "cov_pearson": pearson(cx, cy), "n_cov": len(cx), "mean_cov_sel": float(np.mean(cx)) if cx else None,
                             "mean_official_coverage": float(np.mean(cy)) if cy else None,
                             "reader_accuracy": float(np.mean([reader[c]["correct"] for c in reader])) if reader else None,
                             "gpt5_accuracy": float(np.mean([g["scores"]["task_success"]["accuracy"] for g in grades.values()]))}
        agree += ag
        allx += cx
        ally += cy
    out["pooled"] = {"n": len(agree), "agreement": float(np.mean(agree)) if agree else None,
                     "cov_pearson": pearson(allx, ally), "n_cov": len(allx)}
    out["pass_agreement"] = bool(out["pooled"]["agreement"] is not None and out["pooled"]["agreement"] >= THRESH["agreement"])
    out["pass_cov"] = bool(out["pooled"]["cov_pearson"] is not None and out["pooled"]["cov_pearson"] >= THRESH["cov_pearson"])
    return out


def healthbench(meta: str | None) -> dict:
    out = {"systems": {}}
    xs, ys = [], []
    for s in HB_SYSTEMS:
        o = {str(g["id"]): g["score"] for g in core.read_jsonl(PILOT / f"hb-{s}.gpt41" / "grades.jsonl") if g.get("status") == "ok"}
        lpath = D1 / f"hb-{s}.L" / "grades.jsonl"
        l_ = {str(g["id"]): g["score"] for g in core.read_jsonl(lpath) if g.get("status") == "ok"} if lpath.exists() else {}
        keys = sorted(set(o) & set(l_))
        x, y = [l_[k] for k in keys], [o[k] for k in keys]
        out["systems"][s] = {"n": len(keys), "pearson": pearson(x, y), "mean_L": float(np.mean(x)) if x else None,
                             "mean_gpt41": float(np.mean(y)) if y else None}
        xs += x
        ys += y
    out["pooled"] = {"n": len(xs), "pearson": pearson(xs, ys)}
    out["pass_pearson"] = bool(out["pooled"]["pearson"] is not None and out["pooled"]["pearson"] >= THRESH["hb_pearson"])
    if meta and Path(meta).exists():
        from . import meta_eval
        m = meta_eval.score(meta)
        out["meta_eval"] = {k: v for k, v in m.items() if k != "by_cluster_MF1"}
        out["pass_mf1"] = bool(m["MF1"] is not None and m["missing_or_failed"] / max(1, m["rows"]) < 0.01 and m["MF1"] >= THRESH["mf1"])
    else:
        out["meta_eval"] = None
        out["pass_mf1"] = None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m hrsi.pilot_d1")
    ap.add_argument("--meta")
    ap.add_argument("--out", default=str(D1 / "d1.json"))
    args = ap.parse_args(argv)
    res = {"computed_at": core.now_iso(), "thresholds": THRESH, "maque": maque("reader"), "healthbench": healthbench(args.meta)}
    if (D1 / "mq-off-q8b.reader32b.jsonl").exists():
        res["maque_reader_qwen3_32b"] = maque("reader32b")
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
