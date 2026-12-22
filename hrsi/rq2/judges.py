"""GOAL §4.4 (h): judge swap on HealthBench, stack L (Qwen3-14B grader, the iteration judge) vs stack A (gpt-oss-120b;
A instead of O while the API is stopped, Am40 item 3).

The same seed-1 replies of every system (Test-Main and Test-Hard) are graded by the stack-L HealthBench config
(hbench/configs/stack_L/healthbench.yaml: official template, T 0, grader view official) through the hbench grade
stage, into ROOT/h/<system>-<sub>-L (runs/hrsi/phase4_rq2.sh, `jobs h`); the stack-A grades are the test grades.
Grading test replies with stack L happens only after every learning row has frozen (phase 4 follows test phase 3), so
no test information can reach an acceptance decision (GOAL §2.4 strict separation).
Reported per judge: scores (failures 0; mean clipped to [0, 1]), consensus-only scores (cluster-level rubric items,
the physician-validated part), ranks and Kendall tau between judges; judge-specific gain
  [s_L(X) - s_L(base)] - [s_A(X) - s_A(base)]   paired per example (bootstrap CI, two-sided sign-flip p);
harness RSI = row 1 = base, so its judge-specific gain is 0 by identity; rubric-item agreement of L with A.
"""
from __future__ import annotations

from hbench import core

from . import common, stats

SUBS = ("main", "hard")
JUDGES = ("A", "L")


def grading_jobs(systems_obj: common.Systems, keys: list) -> list:
    out = []
    for s in systems_obj.select(keys, "healthbench"):
        for sub in SUBS:
            gen = s.path("healthbench", "replies", sub=sub, seed=1)
            if gen and (gen / "generations.jsonl").exists():
                out.append((f"rq2-h-{s.key}-{sub}-L", sub, gen, common.root() / "h" / f"{s.key}-{sub}-L"))
            else:
                common.log(f"judges: {s.key} {sub}: no replies; skipped")
    return out


def load(system: common.System, sub: str, judge: str) -> dict:
    gdir = None if judge == "A" else common.root() / "h" / f"{system.key}-{sub}-L"
    if gdir is not None and not (gdir / "grades.jsonl").exists():
        return {}
    return common.hb_records(system, sub, 1, grades_dir=gdir)


def rubric_agreement(a: dict, l: dict) -> dict | None:
    from hbench.pilot_analysis import binary_agreement

    x, y = [], []
    for pid in a:
        ra, rl = a[pid], l.get(pid)
        if not rl or ra["failed"] or not ra.get("graded") or not rl.get("graded"):
            continue
        for ia, il in zip(ra["rubric"], rl["rubric"]):
            if ia["criterion"] == il["criterion"]:
                x.append(ia["met"])
                y.append(il["met"])
    return binary_agreement(x, y) if x else None


def analyze(systems_obj: common.Systems, keys: list) -> dict:
    base = systems_obj.base
    res = {"scores": {}, "ranks": {}, "gain": {}, "agreement": {},
           "note": "judges: L = Qwen3-14B (stack L), A = gpt-oss-120b (stack A, in place of O while the API is stopped)"}
    for sub in SUBS:
        recs = {}
        for s in systems_obj.select(keys, "healthbench"):
            for j in JUDGES:
                r = load(s, sub, j)
                if r and any(v.get("graded") or v["failed"] for v in r.values()):
                    recs[(s.key, j)] = r
        for (k, j), r in recs.items():
            sc = {pid: v["score"] for pid, v in r.items() if v["score"] is not None}
            cons = {pid: c for pid, v in r.items() if (c := common.consensus_score(v)) is not None and (v["failed"] or v.get("graded"))}
            res["scores"][f"{k}/{sub}/{j}"] = {"score": stats.boot_mean(list(sc.values()), "h", k, sub, j, clip=True),
                                               "consensus_only": stats.boot_mean(list(cons.values()), "hc", k, sub, j, clip=True),
                                               "graded": sum(1 for v in r.values() if v.get("graded")), "failed": sum(1 for v in r.values() if v["failed"])}
        for j in JUDGES:
            means = {k: res["scores"][f"{k}/{sub}/{j}"]["score"]["mean"] for (k, jj) in recs if jj == j and res["scores"][f"{k}/{sub}/{j}"]["score"]}
            res["ranks"][f"{sub}/{j}"] = {"means": means, "ranks": stats.ranks(means)} if means else None
        ra, rl = res["ranks"].get(f"{sub}/A"), res["ranks"].get(f"{sub}/L")
        if ra and rl:
            common_keys = sorted(set(ra["means"]) & set(rl["means"]))
            res["ranks"][f"{sub}/kendall_tau_A_L"] = stats.kendall_tau([ra["means"][k] for k in common_keys], [rl["means"][k] for k in common_keys])
            res["ranks"][f"{sub}/n_systems"] = len(common_keys)
        if (base, "A") in recs and (base, "L") in recs:
            bA = {p: v["score"] for p, v in recs[(base, "A")].items() if v["score"] is not None}
            bL = {p: v["score"] for p, v in recs[(base, "L")].items() if v["score"] is not None}
            for k in {kk for kk, _ in recs}:
                if k == base or (k, "A") not in recs or (k, "L") not in recs:
                    continue
                xA = {p: v["score"] for p, v in recs[(k, "A")].items() if v["score"] is not None}
                xL = {p: v["score"] for p, v in recs[(k, "L")].items() if v["score"] is not None}
                ids = set(bA) & set(bL) & set(xA) & set(xL)
                g = {p: (xL[p] - bL[p]) - (xA[p] - bA[p]) for p in ids}
                zero = {p: 0.0 for p in ids}
                d = stats.paired_diff(g, zero, "hgain", k, sub)
                if d:
                    d.update(gain_L=stats.paired_diff({p: xL[p] for p in ids}, {p: bL[p] for p in ids}, "hgl", k, sub, test=False),
                             gain_A=stats.paired_diff({p: xA[p] for p in ids}, {p: bA[p] for p in ids}, "hga", k, sub, test=False))
                res["gain"][f"{k} - {base}/{sub}"] = d
            res["gain"][f"harness RSI - {base}/{sub}"] = {"diff": 0.0, "p": 1.0, "note": "harness RSI = row 1 (Am37/Am40): 0 by identity"}
        for k in {kk for kk, _ in recs}:
            if (k, "A") in recs and (k, "L") in recs:
                res["agreement"][f"{k}/{sub}"] = rubric_agreement(recs[(k, "A")], recs[(k, "L")])
    return res


def status() -> dict:
    out = {}
    for d in sorted((common.root() / "h").glob("*-L")) if (common.root() / "h").exists() else []:
        out[d.name] = {"graded": sum(1 for r in core.latest_records(d / "grades.jsonl").values() if r.get("status") == "ok")}
    return out
