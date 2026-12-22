"""Write tables/ablations.tex (appendix table of the method ablations) and tables/abl_facts.tex (\\ab... macros quoted in
the text) from the ablation runs of 2026-12-05 (amendments Am41, Am43; launcher RAID runs/hrsi/phase4_abl01.sh).

Read-only sources:
  RAID runs/hrsi/<bench>-abl-<ID>-s6221/{frozen.json, rounds.jsonl, edits.jsonl, replication.json}   the learning ledgers
  RAID runs/hrsi/abl/{classify.jsonl, not-finished.jsonl, not-run.json}                               launcher records
  RAID runs/hbench/test/learn/abl-{mq,hb}-<id>-s6221/{mq-id-A/grade, mq-x-A/grade, hb-main500/grade-A, hb-hard/grade-A}
       the sealed stack-A tests (a split counts once its summary.sealed.json exists)
  the row-1 and row-2 test runs, through hrsi/paper_main.py (same extraction, same statistics: per-case means over a
  row's runs, paired bootstrap B = 10,000, sign-flip permutation B = 20,000, fixed seeds)

An ablation whose frozen harness equals H_0 is the row-1 system and one frozen at the hand-written start (A6) is the
row-2 system (Am37): no test is run and the stand-in row is named. Every difference is exploratory (one iteration,
one test run).

    $(PY) -I figures/src/abl_table.py [--quick]      (run from docs/paper/acl_hrsi; `make abl`; needs numpy)
"""
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "hrsi"))
import numpy as np  # noqa: E402
import paper_main as pm  # noqa: E402

# ABL_TABLE_* environment variables redirect the inputs / outputs for an offline test of this script only.
RUNS = os.environ.get("ABL_TABLE_RUNS") or os.path.join(pm.RAID, "runs", "hrsi")
ABL = os.path.join(RUNS, "abl")
TEST_LEARN = os.environ.get("ABL_TABLE_TEST") or os.path.join(pm.TEST, "learn")
_OUT = os.environ.get("ABL_TABLE_OUT")
OUT_TABLE = os.path.join(_OUT or os.path.join(HERE, "..", "..", "tables"), "ablations.tex")
OUT_FACTS = os.path.join(_OUT or os.path.join(HERE, "..", "..", "tables"), "abl_facts.tex")
OUT_JSON = os.path.join(_OUT or pm.STATE, "ablations.json")
SEED = 6221
VARIANTS = [("A2a", "A2a no gate", "Twoa"), ("A2b", "A2b screen only", "Twob"), ("A6", "A6 start from hand-written", "Six")]
BENCHES = [("maque", "mq", "MQ"), ("healthbench", "hb", "HB")]
ENDPOINTS = {"maque": [("id_acc", "mq_id", "acc", "IdAcc"), ("id_cov", "mq_id", "cov", "IdCov"), ("id_nq", "mq_id", "nq", "IdNq"),
                       ("x_acc", "mq_x", "acc", "XAcc"), ("x_cov", "mq_x", "cov", "XCov")],
             "healthbench": [("hb_m500", "hb_main500", "s", "Main"), ("hb_hard", "hb_hard", "s", "Hard")]}
ACCEPT = ("accepted", "accepted_no_gate", "accepted_screening_only")
MINUS = "\\ensuremath{-}"


def pts(x, nd=1):
    v = round(100.0 * x, nd)
    if v == 0:
        v = 0.0
    return (MINUS if v < 0 else "") + f"{abs(v):.{nd}f}"


def num(x, nd=1):
    v = round(x, nd)
    if v == 0:
        v = 0.0
    return (MINUS if v < 0 else "") + f"{abs(v):.{nd}f}"


def read_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    out.append(json.loads(line))
    return out


def replication_ci(run_dir, rp):
    """Paired bootstrap intervals of the calibration-pool differences in replication.json, from replication/calib.jsonl
    (one rollout per case and version): signal u (the run's local signal), raw local score s and reply length."""
    by = {}
    for r in read_jsonl(os.path.join(run_dir, "replication", "calib.jsonl")):
        if r.get("status") == "ok":
            by.setdefault(r.get("label"), {})[r.get("item_id")] = r
    out = {}
    versions = rp.get("versions") or []
    pairs = [(x["version"], x["parent"]) for x in rp.get("per_version") or []]
    if len(versions) > 1:
        pairs.append((versions[-1], versions[0]))
    for v, par in pairs:
        a, b = by.get(f"v{v:03d}") or {}, by.get(f"v{par:03d}") or {}
        ids = sorted(set(a) & set(b))
        if not ids:
            continue
        row = {"n": len(ids), "chars": float(np.mean([a[i]["chars"] for i in ids])), "chars_parent": float(np.mean([b[i]["chars"] for i in ids]))}
        for key in ("u", "s"):
            d = np.array([a[i][key] - b[i][key] for i in ids], dtype=float)
            lo, hi = pm.boot_ci(d, pm.rng_for("abl_table", "replication", os.path.basename(run_dir), v, par, key), pm.B_BOOT)
            row[key] = {"delta": float(d.mean()), "lo": float(lo), "hi": float(hi)}
        out[f"{v}-{par}"] = row
    return out


def ledger(run_dir):
    """What the learning run did: status, rounds, proposals, accepted edits by type, rollouts."""
    info = {"run": os.path.basename(run_dir), "exists": os.path.isdir(run_dir), "frozen": False}
    if not info["exists"]:
        return info
    fz = os.path.join(run_dir, "frozen.json")
    rounds = read_jsonl(os.path.join(run_dir, "rounds.jsonl"))
    edits = read_jsonl(os.path.join(run_dir, "edits.jsonl"))
    info["rounds"] = len(rounds)
    info["proposed"] = len(edits)
    info["decisions"] = {}
    for e in edits:
        info["decisions"][e.get("decision")] = info["decisions"].get(e.get("decision"), 0) + 1
    acc = [e for e in edits if e.get("decision") in ACCEPT]
    info["accepted"] = len(acc)
    info["accepted_types"] = {}
    for e in acc:
        info["accepted_types"][e.get("type")] = info["accepted_types"].get(e.get("type"), 0) + 1
    info["accepted_per_round"] = [sum(1 for e in acc if e.get("round") == r.get("round")) for r in rounds]
    roll = 0
    for r in rounds:
        for stage in (r.get("usage") or {}).values():
            if isinstance(stage, dict):
                roll += int(stage.get("rollouts") or 0)
    info["rollouts"] = roll
    info["wall_h"] = sum(float(r.get("wall_s_this_invocation") or 0) for r in rounds) / 3600.0
    if os.path.exists(fz):
        z = json.load(open(fz))
        info.update(frozen=True, final_version=z.get("final_version"), stop_reason=z.get("stop_reason"),
                    rounds_completed=z.get("rounds_completed"), frozen_at=z.get("frozen_at"), content_sha256=z.get("content_sha256"))
    rep = os.path.join(run_dir, "replication.json")
    if os.path.exists(rep):
        info["replication"] = json.load(open(rep))
        info["replication_ci"] = replication_ci(run_dir, info["replication"])
    # gate statistics of the ledger (one-sided permutation p for an improvement, as in the main runs)
    scr = [e for e in edits if isinstance(e.get("screen"), dict) and e["screen"].get("d_bar") is not None]
    info["screened"] = len(scr)
    info["screen_negative"] = sum(1 for e in scr if e["screen"]["d_bar"] < 0)
    info["static_rejected"] = sum(1 for e in edits if str(e.get("decision", "")).startswith("static"))
    info["confirmed"] = [{"tag": e.get("tag"), "decision": e.get("decision"), "screen_d": e["screen"]["d_bar"], "screen_p": e["screen"].get("p"),
                          "confirm_d": e["confirm"]["d_bar"], "confirm_p": e["confirm"].get("p"), "confirm_n": e["confirm"].get("n")}
                         for e in scr if isinstance(e.get("confirm"), dict) and e["confirm"].get("d_bar") is not None]
    info["accepted_screen"] = [{"tag": e.get("tag"), "d": e["screen"]["d_bar"], "p": e["screen"].get("p"), "n": e["screen"].get("n")}
                               for e in acc if isinstance(e.get("screen"), dict) and e["screen"].get("d_bar") is not None]
    return info


def classify(name):
    """Last launcher record of the run in abl/classify.jsonl -> row1 | row2 | tested | None."""
    last = None
    for r in read_jsonl(os.path.join(ABL, "classify.jsonl")):
        if os.path.basename(str(r.get("run", ""))) == name:
            last = r
    if last is None:
        return None, None
    s = last.get("status", "")
    if s.startswith("identical to H_0"):
        return "row1", s
    if s.startswith("identical to its own start"):
        return "row2", s
    if s.startswith("differs"):
        return "tested", s
    return None, s


def test_dirs(bench, vid):
    pre = "mq" if bench == "maque" else "hb"
    base = os.path.join(TEST_LEARN, f"abl-{pre}-{vid.lower()}-s{SEED}")
    cand = ({"mq_id": "mq-id-A/grade", "mq_x": "mq-x-A/grade"} if bench == "maque"
            else {"hb_main500": "hb-main500/grade-A", "hb_hard": "hb-hard/grade-A"})
    out = {}
    for split, rel in cand.items():
        d = os.path.join(base, rel)
        if os.path.exists(os.path.join(d, "summary.sealed.json")) and os.path.exists(os.path.join(d, "grades.jsonl")):
            out[split] = d
    return base, out


def vec(recs, split, metric, id_list):
    if split.startswith("mq"):
        return np.array([float(recs[i][metric]) if i in recs and recs[i]["ok"] else 0.0 for i in id_list])
    return np.array([recs[i]["s"] if i in recs and recs[i]["ok"] else 0.0 for i in id_list])


def row_mean(data, key, endpoint):
    mat, idxs, id_list = pm.stack(data, key, endpoint)
    return (mat.mean(axis=0) if len(idxs) else None), len(idxs), id_list


def main(argv):
    quick = "--quick" in argv
    n_boot, n_perm = (1000, 2000) if quick else (pm.B_BOOT, pm.B_PERM)
    log = lambda s: print(s, file=sys.stderr, flush=True)
    data = pm.load_everything(True, lambda s: None)
    ids = data["ids"]
    id_of = {"mq_id": ids["mq_id"], "mq_x": ids["mq_x"], "hb_main500": ids["hb_m500"], "hb_hard": ids["hb_hard"]}
    not_run = json.load(open(os.path.join(ABL, "not-run.json"))) if os.path.exists(os.path.join(ABL, "not-run.json")) else {}
    not_finished = read_jsonl(os.path.join(ABL, "not-finished.jsonl"))
    res = {"written_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"), "n_boot": n_boot, "n_perm": n_perm,
           "runs": {}, "baseline": {}, "not_run": not_run, "not_finished": not_finished, "sources": []}
    # baselines on the same cases: row 1 (three runs) and row 2 (hand-written; A6's start)
    for key in ("One", "Two"):
        res["baseline"][key] = {}
        for bench, _, _ in BENCHES:
            for ep, split, metric, _ in ENDPOINTS[bench]:
                m, k, _ = row_mean(data, key, ep)
                res["baseline"][key][ep] = {"mean": float(m.mean()) if m is not None else None, "n_runs": k}
    for vid, label, tag in VARIANTS:
        for bench, pre, btag in BENCHES:
            name = f"{bench}-abl-{vid}-s{SEED}"
            run_dir = os.path.join(RUNS, name)
            info = ledger(run_dir)
            cls, cls_text = classify(name)
            info["classified"], info["classified_text"] = cls, cls_text
            base, dirs = test_dirs(bench, vid)
            info["test_dir"], info["tested_splits"] = base, sorted(dirs)
            info["cells"], info["vs_row1"], info["vs_row2"] = {}, {}, {}
            for ep, split, metric, _ in ENDPOINTS[bench]:
                if split not in dirs:
                    continue
                gpath = os.path.join(dirs[split], "grades.jsonl")
                fn = pm.extract_maque if split.startswith("mq") else pm.extract_hb
                recs = pm.cached(gpath, fn, True, *((data["cases"],) if split.startswith("mq") else ()))
                id_list = id_of[split]
                v = vec(recs, split, metric, id_list)
                failed = sum(1 for i in id_list if not (i in recs and recs[i]["ok"]))
                info["cells"][ep] = {"mean": pm.run_score(v, ep), "n": len(id_list), "failed": failed}
                sp = os.path.join(dirs[split], "summary.sealed.json")
                res["sources"].append({"file": sp, "sha256": pm.sha256_file(sp)})
                gen = (json.load(open(sp)).get("generate") or {})
                if gen.get("mean_response_chars") is not None:      # HealthBench: mean reply length of the sealed run
                    info["cells"][ep]["chars"] = float(gen["mean_response_chars"])
                for other, store in (("One", "vs_row1"), ("Two", "vs_row2")):
                    m, k, _ = row_mean(data, other, ep)
                    if m is None:
                        continue
                    d = v - m
                    nm = f"abl:{name}-{other}:{ep}"
                    lo, hi = pm.boot_ci(d, pm.rng_for("abl_table", "boot", nm), n_boot)
                    info[store][ep] = {"delta": float(d.mean()), "lo": lo, "hi": hi, "n": len(d), "runs_other": k,
                                       "p": pm.sign_flip_p(d, pm.rng_for("abl_table", "perm", nm), n_perm)}
            res["runs"][name] = info
            log(f"{name}: exists {info['exists']} frozen {info['frozen']} accepted {info.get('accepted')} "
                f"class {cls} tested {sorted(dirs)}")
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=1)
    if quick:
        print(json.dumps({k: {"frozen": v["frozen"], "accepted": v.get("accepted"), "decisions": v.get("decisions"),
                              "class": v["classified"], "cells": v["cells"], "vs_row1": v["vs_row1"]} for k, v in res["runs"].items()}, indent=1))
        return 0
    write(res)
    log(f"wrote {os.path.normpath(OUT_TABLE)}, {os.path.normpath(OUT_FACTS)} and {OUT_JSON}")
    return 0


def cell_txt(info, ep, base):
    """Table cell: the tested value, the stand-in row, or why there is none."""
    if not info["exists"]:
        return "--"
    if ep in info["cells"]:
        return pts(info["cells"][ep]["mean"])
    if info["classified"] == "row1":
        return "$=$ r1"
    if info["classified"] == "row2":
        return "$=$ r2"
    if not info["frozen"]:
        return "n.f."
    return "n.t."


def write(res):
    facts = {}

    def put(name, value):
        assert name.isalpha() and name not in facts, name
        facts[name] = value

    R, B = res["runs"], res["baseline"]
    rows = []
    for key, lab in (("One", "\\method{} (full; $=$ row 1)"), ("Two", "Row 2 (hand-written prompt)")):
        c = B[key]
        rows.append(f"        {lab} & " + " & ".join(pts(c[ep]["mean"]) if c[ep]["mean"] is not None else "--"
                                                    for ep in ("id_acc", "id_cov", "x_acc", "x_cov", "hb_m500", "hb_hard"))
                    + (" & 0 / 0 \\\\" if key == "One" else " & -- \\\\"))
    rows.append("        \\midrule")
    for vid, label, tag in VARIANTS:
        mq, hb = R[f"maque-abl-{vid}-s{SEED}"], R[f"healthbench-abl-{vid}-s{SEED}"]
        cells = [cell_txt(mq, ep, B) for ep in ("id_acc", "id_cov", "x_acc", "x_cov")] + [cell_txt(hb, ep, B) for ep in ("hb_m500", "hb_hard")]
        ed = " / ".join((str(x["accepted"]) if x["exists"] and x.get("accepted") is not None else "--") for x in (mq, hb))
        rows.append(f"        \\quad {label} & " + " & ".join(cells) + f" & {ed} \\\\")
        for bench, pre, btag in BENCHES:
            info = R[f"{bench}-abl-{vid}-s{SEED}"]
            if not info["exists"]:
                continue
            put(f"ab{tag}{btag}Accepted", str(info.get("accepted", 0)))
            put(f"ab{tag}{btag}Proposed", str(info.get("proposed", 0)))
            put(f"ab{tag}{btag}Rounds", str(info.get("rounds", 0)))
            put(f"ab{tag}{btag}Rollouts", f"{info.get('rollouts', 0):,}".replace(",", "{,}"))
            at = info.get("accepted_types") or {}
            for short, typ in (("AccRules", "rule_add"), ("AccPrompt", "prompt_edit"), ("AccWorkflow", "workflow_set"), ("AccBank", "bank_refresh")):
                put(f"ab{tag}{btag}{short}", str(at.get(typ, 0)))
            other = sum(v for k, v in at.items() if k not in ("rule_add", "prompt_edit", "workflow_set", "bank_refresh"))
            put(f"ab{tag}{btag}AccOther", str(other))
            put(f"ab{tag}{btag}Screened", str(info.get("screened", 0)))
            put(f"ab{tag}{btag}ScreenNeg", str(info.get("screen_negative", 0)))
            put(f"ab{tag}{btag}StaticRej", str(info.get("static_rejected", 0)))
            conf = info.get("confirmed") or []
            put(f"ab{tag}{btag}Confirmed", str(len(conf)))
            if conf:
                put(f"ab{tag}{btag}ConfScreenD", " and ".join(pts(c["screen_d"]) for c in conf))
                put(f"ab{tag}{btag}ConfD", " and ".join(pts(c["confirm_d"]) for c in conf))
                put(f"ab{tag}{btag}ConfP", " and ".join(pm.pv(c["confirm_p"]) for c in conf))
                put(f"ab{tag}{btag}ConfN", str(conf[0].get("confirm_n")))
            asc = info.get("accepted_screen") or []
            if asc:
                put(f"ab{tag}{btag}AccScreenD", " and ".join(pts(c["d"]) for c in asc))
                put(f"ab{tag}{btag}AccScreenP", " and ".join(pm.pv(c["p"]) for c in asc))
                put(f"ab{tag}{btag}AccScreenN", str(asc[0].get("n")))
            rp = info.get("replication")
            if rp:
                pv_ = rp.get("per_version") or []
                put(f"ab{tag}{btag}ReplN", str(len(pv_)))
                put(f"ab{tag}{btag}ReplSign", str(sum(1 for x in pv_ if x.get("replicated_sign"))))
                put(f"ab{tag}{btag}ReplCases", str(rp.get("n_items")))
                put(f"ab{tag}{btag}ReplD", " and ".join(pts(x["calib"]["d_bar"]) for x in pv_))
                put(f"ab{tag}{btag}ReplP", " and ".join(pm.pv(x["calib"]["p"]) for x in pv_))
                rc = info.get("replication_ci") or {}
                per = [rc.get(f"{x['version']}-{x['parent']}") for x in pv_]
                if per and all(per):
                    put(f"ab{tag}{btag}ReplDCI", " and ".join(f"{pts(c['u']['delta'])} [{pts(c['u']['lo'])}, {pts(c['u']['hi'])}]" for c in per))
                vs = rp.get("versions") or []
                fin = rc.get(f"{vs[-1]}-{vs[0]}") if len(vs) > 1 else None
                if fin:
                    put(f"ab{tag}{btag}ReplFinalCI", f"[{pts(fin['u']['lo'])}, {pts(fin['u']['hi'])}]")
                    put(f"ab{tag}{btag}ReplFinalRaw", pts(fin["s"]["delta"]))
                    put(f"ab{tag}{btag}ReplFinalRawCI", f"[{pts(fin['s']['lo'])}, {pts(fin['s']['hi'])}]")
                    put(f"ab{tag}{btag}ReplChars", f"{round(fin['chars']):,}".replace(",", "{,}"))
                    put(f"ab{tag}{btag}ReplCharsStart", f"{round(fin['chars_parent']):,}".replace(",", "{,}"))
                fv = rp.get("final_vs_start")
                if fv:
                    put(f"ab{tag}{btag}ReplFinalD", pts(fv["d_bar"]))
                    put(f"ab{tag}{btag}ReplFinalP", pm.pv(fv["p"]))
            for ep, split, metric, short in ENDPOINTS[bench]:
                if ep in info["cells"]:
                    scale = pts if metric != "nq" else (lambda x: num(x, 1))
                    put(f"ab{tag}{short}", scale(info["cells"][ep]["mean"]))
                    if "chars" in info["cells"][ep]:
                        put(f"ab{tag}{short}Chars", f"{round(info['cells'][ep]['chars']):,}".replace(",", "{,}"))
                for store, vs in (("vs_row1", "DOne"), ("vs_row2", "DTwo")):
                    c = info[store].get(ep)
                    if c:
                        if metric == "nq":
                            put(f"ab{tag}{short}{vs}", num(c["delta"], 1))
                            put(f"ab{tag}{short}{vs}CI", f"[{num(c['lo'], 1)}, {num(c['hi'], 1)}]")
                        else:
                            put(f"ab{tag}{short}{vs}", pts(c["delta"]))
                            put(f"ab{tag}{short}{vs}CI", f"[{pts(c['lo'])}, {pts(c['hi'])}]")
                        put(f"ab{tag}{short}{vs}P", pm.pv(c["p"]))
                        if metric != "nq":
                            put(f"ab{tag}{short}{vs}Abs", f"{abs(round(100.0 * c['delta'], 1)):.1f}")
    head = (f"% GENERATED by figures/src/abl_table.py (make abl) at {res['written_at']}; do not edit by hand.\n"
            f"% Sources: RAID runs/hrsi/<bench>-abl-<ID>-s{SEED}/ ledgers, runs/hrsi/abl/, sealed stack-A tests under\n"
            f"%   runs/hbench/test/learn/abl-*-s{SEED}/ ({len(res['sources'])} sealed summaries; copy with hashes: {OUT_JSON}).\n")
    table = head + (
        "% Ablations: .agent/GOAL.md §4.6. 2026-12-05 (Am41, Am43): five of the eleven planned iterations, three rounds each,\n"
        "% on GPUs 0-1; A1, A2b on MAQuE, A3a and A3b were not run. Component deletions are void (the full method froze at H_0).\n"
        "\\begin{table*}[t]\n"
        "    \\caption{Method ablations under stack \\stackA{} (scores $\\times100$): accuracy and coverage on MAQuE Test-ID and "
        "Test-X, score on the 500-case half of HealthBench Test-Main (M-500) and on Test-Hard, and the number of accepted edits "
        "on MAQuE / HealthBench. Each ablation is one new iteration from seed 6221, capped at three rounds (Am41) and tested "
        "once; rows 1 and 2 are means over their runs on the same cases. ``$=$ r1'' / ``$=$ r2'': the frozen harness is the "
        "row-1 / row-2 system and was not tested again (Am37); n.f.: not frozen within the time limit; n.t.: not tested; --: "
        "not run (Am43). Not run at all: A1 (reflector Qwen3-32B), A3a and A3b (other signals). Every difference is "
        "exploratory, with unadjusted intervals and $p$-values.}\n"
        "    \\label{tab:ablations}\n"
        "    \\renewcommand{\\arraystretch}{1.0}\n"
        "    \\centering \\footnotesize \\setlength{\\tabcolsep}{4pt}\n"
        "    \\begin{tabular}{lccccccc}\n"
        "        \\toprule\n"
        "        & \\multicolumn{2}{c}{\\textbf{MAQuE Test-ID}} & \\multicolumn{2}{c}{\\textbf{MAQuE Test-X}} & "
        "\\multicolumn{2}{c}{\\textbf{HealthBench}} & \\\\\n"
        "        \\textbf{Variant} & \\textbf{Acc.} & \\textbf{Cov.} & \\textbf{Acc.} & \\textbf{Cov.} & \\textbf{M-500} & \\textbf{Hard} & \\textbf{\\#Edits} \\\\\n"
        "        \\midrule\n"
        + "\n".join(rows) + "\n"
        "        \\bottomrule\n"
        "    \\end{tabular}\n"
        "\\end{table*}\n")
    with open(OUT_TABLE, "w") as f:
        f.write(table)
    lines = [head.rstrip("\n"),
             "% Macros (\\ab<Variant><Quantity>): Twoa = A2a, Twob = A2b, Six = A6; MQ / HB = benchmark of a learning ledger;",
             "% IdAcc, IdCov, IdNq, XAcc, XCov, Main (M-500), Hard = test cells; ...DOne / ...DTwo = difference to row 1 / row 2",
             "% (per-case mean over that row's runs) with CI and unadjusted sign-flip p."]
    for k in sorted(facts):
        lines.append(f"\\newcommand{{\\{k}}}{{{facts[k]}}}")
    with open(OUT_FACTS, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
