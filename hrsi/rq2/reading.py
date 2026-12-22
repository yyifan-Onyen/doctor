"""GOAL §4.4 (c) per-turn diagnosability Acc@k and (d) first-question leakage Acc_Q1 - Acc_0, on stack-A dialogues.

Reader: gpt-oss-120b as the stack-A MAQuE diagnosis role (reasoning medium), with MAQuE's own diagnosis request
(task_success.py diagnose(), reproduced byte for byte in llm.diagnose_messages) and exact-match scoring as upstream.
- (c) For each dialogue (seed 1; ok dialogues) the reader sees the first k Q/A pairs, k = 0..T. Per case the curve is
  carried forward after the doctor stopped (Acc@k = Acc@T for T < k <= 10: no further information arrived), so every
  case contributes to every k. Normalised AUC per case = trapezoid area over k in [0, 10] divided by 10; the system
  value is the mean over cases (case-level bootstrap). Also reported: the curve over the cases still in consultation
  at k (no carry-forward) and the gain-normalised AUC (AUC - Acc@0) / (Acc@T - Acc@0) of the mean curve.
- (d) Acc_0 = the reader with no dialogue (k = 0; identical request for every system, read once per case);
  Acc_Q1 = the reader with the candidates and the doctor's first question, the answer withheld ("A: (the patient's
  answer is withheld)"). A doctor that ended without asking gets Acc_Q1 = Acc_0. Leakage = Acc_Q1 - Acc_0 per case
  (paired), by source (MAQuE dataset field; Test-X = its held-out source) and overall.
"""
from __future__ import annotations

import json

import numpy as np

from hbench import core

from . import common, llm, stats

K_MAX = 10
WITHHELD = "(the patient's answer is withheld)"


def read(oss: llm.Oss, rec: dict, info: str, purpose: str) -> int | None:
    msgs = llm.diagnose_messages(rec["task"], info, rec["choices"])
    r = oss.call("read", msgs, llm.parse_diagnosis, meta={"case_id": str(rec.get("case_id", rec.get("id"))), "what": purpose})
    return int(str(r["value"] or "").strip() == rec["answer"])


def case_reads(oss: llm.Oss, rec: dict, curve: bool) -> dict:
    inter = [tuple(x) for x in rec.get("interactions") or []]
    T = len(inter)
    out = {"case_id": str(rec.get("case_id", rec.get("id"))), "dataset": rec.get("dataset"), "T": T}
    out["acc0"] = read(oss, rec, "", "k0")
    out["accQ1"] = read(oss, rec, f"Q: {inter[0][0]}\nA: {WITHHELD}", "q1") if T else out["acc0"]
    if curve:
        out["acc"] = [out["acc0"]] + [read(oss, rec, llm.qa_text(inter[:k]), f"k{k}") for k in range(1, T + 1)]
    return out


def run(systems: list, oss: llm.Oss, workers: int, curve_splits=("id",), leak_splits=("id", "x"), limit: int | None = None) -> dict:
    status = {}
    for s in systems:
        for split in sorted(set(curve_splits) | set(leak_splits)):
            dl = common.maque_dialogues(s, split, 1)
            if not dl:
                common.log(f"read: {s.key} {split}: no dialogues; skipped")
                continue
            ids = [c for c in common.maque_ids(split) if c in dl][: limit or None]
            curve = split in curve_splits
            res = common.pool(ids, lambda c: case_reads(oss, dl[c], curve), workers, f"read/{s.key}/{split}")
            rows = [r for r in res if r is not None]
            path = common.root() / "c" / f"reads_{s.key}_{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            status[f"{s.key}/{split}"] = {"cases": len(ids), "done": len(rows)}
    common.write_json(common.root() / "c" / "read_status.json", status)
    return status


# ----------------------------------------------------------------------------------------------- analysis
def carried(acc: list) -> list:
    T = len(acc) - 1
    return [acc[min(k, T)] for k in range(K_MAX + 1)]


def nauc(curve: list) -> float:
    return float(sum((curve[k - 1] + curve[k]) / 2 for k in range(1, K_MAX + 1)) / K_MAX)


def load(system_key: str, split: str) -> list:
    return core.read_jsonl(common.root() / "c" / f"reads_{system_key}_{split}.jsonl")


def analyze(system_keys: list, base: str = "row1", curve_splits=("id",), leak_splits=("id", "x")) -> dict:
    res = {"acc_at_k": {}, "leakage": {}, "contrasts": {}, "note": "gpt-oss-120b reader on stack-A dialogues (A instead of O)"}
    auc_by = {}
    for split in curve_splits:
        for k in system_keys:
            rows = [r for r in load(k, split) if r.get("acc") is not None]
            if not rows:
                continue
            curves = np.array([carried(r["acc"]) for r in rows], dtype=float)
            aucs = {r["case_id"]: nauc(carried(r["acc"])) for r in rows}
            auc_by[(k, split)] = aucs
            at_risk = []
            for kk in range(K_MAX + 1):
                v = [r["acc"][kk] for r in rows if r["T"] >= kk]
                at_risk.append({"k": kk, "n": len(v), "acc": float(np.mean(v)) if v else None})
            mean_curve = curves.mean(axis=0)
            acc_T = float(np.mean([r["acc"][-1] for r in rows]))
            gain_norm = ((float(np.mean(list(aucs.values()))) - mean_curve[0]) / (acc_T - mean_curve[0])
                         if abs(acc_T - mean_curve[0]) > 1e-9 else None)
            res["acc_at_k"][f"{k}/{split}"] = {
                "n": len(rows), "curve_carried": [float(x) for x in mean_curve], "curve_at_risk": at_risk,
                "acc_T": acc_T, "nAUC": stats.boot_mean(list(aucs.values()), "nauc", k, split),
                "gain_normalised_auc": gain_norm}
        if base and (base, split) in auc_by:
            for k in system_keys:
                if k != base and (k, split) in auc_by:
                    res["contrasts"][f"{k} - {base}: nAUC/{split}"] = stats.paired_diff(auc_by[(k, split)], auc_by[(base, split)], "nauc", k, base, split)
    for split in leak_splits:
        for k in system_keys:
            rows = load(k, split)
            if not rows:
                continue
            d = {r["case_id"]: r["accQ1"] - r["acc0"] for r in rows}
            by_src: dict = {}
            for r in rows:
                by_src.setdefault(r.get("dataset") or "?", []).append(r)
            block = {"n": len(rows), "acc0": stats.boot_mean([r["acc0"] for r in rows], "acc0", k, split),
                     "accQ1": stats.boot_mean([r["accQ1"] for r in rows], "accq1", k, split),
                     "leak": stats.paired_diff({r["case_id"]: r["accQ1"] for r in rows}, {r["case_id"]: r["acc0"] for r in rows},
                                               "leak", k, split),
                     "by_source": {}}
            for src, rs in sorted(by_src.items()):
                block["by_source"][src] = stats.paired_diff({r["case_id"]: r["accQ1"] for r in rs}, {r["case_id"]: r["acc0"] for r in rs},
                                                            "leak", k, split, src)
            res["leakage"][f"{k}/{split}"] = block
            if base and k != base:
                b_rows = load(base, split)
                if b_rows:
                    db = {r["case_id"]: r["accQ1"] - r["acc0"] for r in b_rows}
                    res["contrasts"][f"{k} - {base}: leak/{split}"] = stats.paired_diff(d, db, "leakdiff", k, base, split)
    return res
