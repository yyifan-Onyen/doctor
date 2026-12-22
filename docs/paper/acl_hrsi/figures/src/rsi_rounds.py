"""Write tables/rsi_rounds.tex and tables/rsi_facts.tex: where the six harness-RSI main iterations stopped.

Reads the edit ledgers of the frozen main runs (RAID runs/hrsi/{maque,healthbench}-rsi-s{6221,1731,9083}/: frozen.json,
rounds.jsonl, edits.jsonl, budget.json) and the gate thresholds of runs/hrsi/protocol_v1.json, and writes
  tables/rsi_rounds.tex  the per-round table of Section 5.2 (seeds pooled per benchmark and round) and the candidates
                         forwarded to confirmation;
  tables/rsi_facts.tex   \\newcommand macros (\\rsi<Name>) for every ledger number quoted in the text, and for row 9 of
                         the compute table (tables/cost.tex).
GOAL §4.9 (supplementary rule: a failed self-improvement is reported with its per-round iteration signal), §4.5 (h);
amendment Am37. Read-only: standard library, no model, GPU or API call; nothing under RAID is written. Exits without
writing if a run is not frozen.

    $(PY) -I figures/src/rsi_rounds.py [RUNS_DIR]      (run from docs/paper/acl_hrsi; `make rounds`)
"""
import hashlib
import json
import math
import os
import statistics as st
import sys

DEFAULT_DIR = "/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/hrsi"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_TABLE = os.path.join(HERE, "..", "..", "tables", "rsi_rounds.tex")
OUT_FACTS = os.path.join(HERE, "..", "..", "tables", "rsi_facts.tex")
BENCHES = [("maque", "MAQuE", "MQ"), ("healthbench", "HealthBench", "HB")]
SEEDS = [6221, 1731, 9083]
N_CONFIRM = {"maque": 150, "healthbench": 300}  # GOAL §3.7 / protocol_v1.json iteration sizes, checked against the ledger
WORSE_P = 0.95  # screening p >= 0.95: the candidate is below H_t at one-sided level 0.05 (sign-flip test, B = 20,000)
Z_ALPHA, Z_POWER = 1.6449, 0.8416  # one-sided 0.05 and 80% power (normal approximation)
SHORT_TYPES = {"rule_add": "rule", "rule_edit": "rule edit", "rule_delete": "rule del.", "rule_merge": "rule merge",
               "prompt_edit": "prompt", "workflow_set": "workflow", "bank_refresh": "bank"}
TYPES = {"rule_add": "rule add", "rule_edit": "rule edit", "rule_delete": "rule del.", "rule_merge": "rule merge",
         "prompt_edit": "prompt", "workflow_set": "workflow", "bank_refresh": "bank"}
GUARD_NAMES = {  # protocol_v1.json gate.guards, as named in the paper
    "healthbench": {"s": "unpenalized score", "axis_accuracy": "accuracy axis", "neg_hit_rate": "met negative items",
                    "failed": "failures"},
    "maque": {"correct": "reader accuracy", "p_true": "$p_L$", "cov_sel": "$\\covsel$", "hit_rate": "hit rate",
              "multi_q": "multi-question rate", "n_questions": "\\#questions", "turn_fail_rate": "failed turns",
              "adherence": "adherence", "coherence": "coherence", "clarity": "clarity", "empathy": "empathy"},
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pts(x, nd=2):  # utility on the points scale (x 100), signed with a minus that works in text and math mode
    v = 100 * x
    s = f"{v:.{nd}f}"
    return s.replace("-", "\\ensuremath{-}") if v < 0 else s


WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]


def word(n):  # small counts are spelled out in running text
    return WORDS[n] if 0 <= n < len(WORDS) else num(n)


def num(n):
    return f"{n:,}"


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def load(runs_dir):
    runs, sources = {}, []
    for bench, _, _ in BENCHES:
        for seed in SEEDS:
            d = os.path.join(runs_dir, f"{bench}-rsi-s{seed}")
            paths = {k: os.path.join(d, f) for k, f in
                     [("frozen", "frozen.json"), ("rounds", "rounds.jsonl"), ("edits", "edits.jsonl"), ("budget", "budget.json")]}
            if not os.path.exists(paths["frozen"]):
                sys.exit(f"{d} is not frozen; nothing written")
            runs[(bench, seed)] = {"frozen": json.load(open(paths["frozen"])), "rounds": jsonl(paths["rounds"]),
                                   "edits": jsonl(paths["edits"]), "budget": json.load(open(paths["budget"]))}
            sources += [paths[k] for k in ("frozen", "rounds", "edits", "budget")]
    return runs, sources


def screened(edits):
    return [e for e in edits if e.get("screen") and e["screen"].get("d_bar") is not None]


def round_stats(edits, rounds):
    sc = screened(edits)
    d = [e["screen"]["d_bar"] for e in sc]
    return {"proposed": len(edits), "static": sum(1 for e in edits if e.get("decision") == "static_reject"),
            "screened": len(sc), "neg": sum(1 for x in d if x < 0), "pos": sum(1 for x in d if x > 0),
            "worse": sum(1 for e in sc if e["screen"]["p"] >= WORSE_P),
            "shortlisted": sum(1 for e in sc if e["screen"].get("shortlisted")),
            "confirmed": sum(1 for e in edits if e.get("confirm")),
            "accepted": sum(1 for r in rounds if r.get("accepted")),
            "median": st.median(d) if d else None, "min": min(d) if d else None, "max": max(d) if d else None,
            # u(H_t) on the round's fresh screening cases: one value per run and round (shared by its candidates)
            "cur": sorted({e["screen"]["mean_cur"] for e in sc})}


def bench_facts(bench, tag, runs, tot, b_edits):
    sc = screened(b_edits)
    sd_med = st.median(e["screen"]["sd_d"] for e in sc)
    n_c = {e["confirm"]["n"] for e in b_edits if e.get("confirm")}
    assert n_c <= {N_CONFIRM[bench]}, (bench, n_c)
    # Minimum detectable utility difference of the confirmation stage at 80% power, one-sided 0.05, with the median
    # per-case SD of the screening differences (normal approximation): (z_a + z_b) * SD / sqrt(n_c).
    mde = (Z_ALPHA + Z_POWER) * sd_med / math.sqrt(N_CONFIRM[bench])
    bud = [runs[(bench, s)]["budget"] for s in SEEDS]
    roll = [b["rollouts"]["total"] for b in bud]
    cap = {b["rollout_cap_per_iteration"] for b in bud}
    assert len(cap) == 1
    cap = cap.pop()
    # Row 9 of the compute table, per iteration: local calls = every stack-L call except the doctor and the reflector.
    local = [sum(v.get("calls", 0) for k, v in b["tokens"].items() if k not in ("doctor", "reflector")) for b in bud]
    refl_tok = [sum(b["tokens"]["reflector"][k] for k in ("prompt_tokens", "completion_tokens")) for b in bud]
    gpu = [b["gpu_hours_upper"] for b in bud]
    return {
        f"Proposed{tag}": str(tot["proposed"]), f"Screened{tag}": str(tot["screened"]), f"Neg{tag}": str(tot["neg"]),
        f"Pos{tag}": str(tot["pos"]), f"Worse{tag}": str(tot["worse"]), f"Shortlisted{tag}": str(tot["shortlisted"]),
        f"Confirmed{tag}": str(tot["confirmed"]), f"Median{tag}": pts(tot["median"]), f"Min{tag}": pts(tot["min"]),
        f"Max{tag}": pts(tot["max"]), f"CurMin{tag}": pts(min(tot["cur"]), 1), f"CurMax{tag}": pts(max(tot["cur"]), 1),
        f"Sd{tag}": f"{100 * sd_med:.1f}", f"Mde{tag}": f"{100 * mde:.1f}",
        f"Ns{tag}": "/".join(str(n) for n in sorted({e["screen"]["n"] for e in sc})), f"Nc{tag}": str(N_CONFIRM[bench]),
        f"RollMin{tag}": num(min(roll)), f"RollMax{tag}": num(max(roll)), f"Cap{tag}": num(cap),
        f"CapShareMin{tag}": f"{100 * min(roll) / cap:.0f}", f"CapShareMax{tag}": f"{100 * max(roll) / cap:.0f}",
        f"Rounds{tag}": "/".join(sorted({str(len(runs[(bench, s)]["rounds"])) for s in SEEDS})),
        f"FinalVersion{tag}": "/".join(sorted({str(runs[(bench, s)]["frozen"]["final_version"]) for s in SEEDS})),
        f"Stop{tag}": "; ".join(sorted({runs[(bench, s)]["frozen"]["stop_reason"] for s in SEEDS})),
        f"QShare{tag}": str(sum(1 for e in b_edits if e.get("category") == "Q")),
        f"RuleAdd{tag}": str(sum(1 for e in b_edits if e.get("type") == "rule_add")),
        f"CostRoll{tag}": f"{num(round(st.mean(roll)))}\\ensuremath{{_{{\\pm{num(round(st.stdev(roll)))}}}}}",
        f"CostLocal{tag}": f"{st.mean(local) / 1000:.0f}k",
        f"CostReflCalls{tag}": "/".join(sorted({str(b["reflector_calls"]) for b in bud})),
        f"CostReflTok{tag}": f"{st.mean(refl_tok) / 1000:.0f}k",
        f"CostGpu{tag}": f"\\ensuremath{{\\leq}}{st.mean(gpu):.1f}",
    }


def main():
    runs_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    runs, sources = load(runs_dir)
    proto_path = os.path.join(runs_dir, "protocol_v1.json")
    gate = json.load(open(proto_path))["gate"]
    sources.append(proto_path)
    p_conf, delta = gate["confirm"]["p"], gate["confirm"]["delta"]
    for (bench, seed), r in runs.items():  # sanity: the facts this table states
        fz = r["frozen"]
        assert fz["bench"] == bench and int(fz["seed"]) == seed, (bench, seed)
        assert len(r["rounds"]) == fz["rounds_completed"], (bench, seed)

    facts, per_bench, conf_rows, all_edits, all_rounds = {}, {}, [], [], []
    for bench, name, tag in BENCHES:
        b_edits = [e for s in SEEDS for e in runs[(bench, s)]["edits"]]
        b_rounds = [x for s in SEEDS for x in runs[(bench, s)]["rounds"]]
        all_edits += b_edits
        all_rounds += b_rounds
        rows = []
        for rd in sorted({e["round"] for e in b_edits}):
            rows.append((str(rd), round_stats([e for e in b_edits if e["round"] == rd],
                                              [x for x in b_rounds if x["round"] == rd])))
        tot = round_stats(b_edits, b_rounds)
        rows.append(("All", tot))
        per_bench[bench] = rows
        facts.update(bench_facts(bench, tag, runs, tot, b_edits))
        for s in SEEDS:
            for e in runs[(bench, s)]["edits"]:
                if e.get("confirm"):
                    cf = e["confirm"]
                    # every forwarded candidate failed p and delta: the bottom panel counts the failed guards only
                    assert not cf["p"] < p_conf and not cf["d_bar"] >= delta, (bench, s, e["tag"])
                    guards = e.get("guards") or []
                    conf_rows.append({"bench": bench, "short": tag, "seed": s, "round": e["round"],
                                      "edit": f"{e.get('category') or '--'} {SHORT_TYPES.get(e['type'], e['type'])}",
                                      "screen": f"{pts(e['screen']['d_bar'])} ({e['screen']['p']:.2f})",
                                      "confirm": f"{pts(cf['d_bar'])} ({cf['p']:.2f})",
                                      "screen_d": e["screen"]["d_bar"], "confirm_d": cf["d_bar"],
                                      "failed": [g["metric"] for g in guards if not g.get("pass")], "n_guards": len(guards)})

    tot = round_stats(all_edits, all_rounds)
    facts.update({
        "Iterations": str(len(runs)), "Proposed": str(tot["proposed"]), "Static": str(tot["static"]),
        "Screened": str(tot["screened"]), "Neg": str(tot["neg"]), "Pos": str(tot["pos"]), "Worse": str(tot["worse"]),
        "WorseExpected": f"{(1 - WORSE_P) * tot['screened']:.1f}", "Shortlisted": str(tot["shortlisted"]),
        "Confirmed": str(tot["confirmed"]), "Accepted": str(tot["accepted"]),
        "RoundsAll": "/".join(sorted({str(len(r["rounds"])) for r in runs.values()})),
        "ConfReused": str(sum(1 for e in all_edits if e.get("reused_confirmation"))),
    })
    for k in ("Iterations", "Static", "Shortlisted", "Confirmed", "Accepted"):  # word forms for running text
        facts[k + "Word"] = word(int(facts[k]))
    facts["RoundsAllWord"] = "/".join(word(int(x)) for x in facts["RoundsAll"].split("/"))
    if conf_rows:  # forwarded candidates: screening estimate, confirmation estimate and the loss between them
        scr = [r["screen_d"] for r in conf_rows]
        cnf = [r["confirm_d"] for r in conf_rows]
        loss = [a - b for a, b in zip(scr, cnf)]
        facts.update({"ConfScreenMin": pts(min(scr)), "ConfScreenMax": pts(max(scr)), "ConfMin": pts(min(cnf)),
                      "ConfMax": pts(max(cnf)), "ShrinkMin": pts(min(loss), 1), "ShrinkMax": pts(max(loss), 1)})
    failed_by = {}
    for r in conf_rows:
        for g in r["failed"]:
            if g not in failed_by.setdefault(r["bench"], []):
                failed_by[r["bench"]].append(g)
    guard_note = "; ".join(f"{name}: " + ", ".join(GUARD_NAMES[b].get(g, g.replace("_", " ")) for g in failed_by[b])
                           for b, name, _ in BENCHES if b in failed_by)
    static = sorted({"; ".join(map(str, e.get("static_fail") or [])) for e in all_edits if e.get("decision") == "static_reject"})

    hdr = ["% GENERATED by figures/src/rsi_rounds.py (make rounds); do not edit by hand. Read-only on RAID; sources (sha256):",
           *[f"%   {p} {sha256(p)[:16]}" for p in sources],
           f"% Static rejections: {static}"]

    # ---------------------------------------------------------------- table
    t = hdr + [
        f"% Failed guards of the forwarded candidates: {guard_note}",
        "\\begin{table}[t]",
        "    \\caption{Where the \\method{} iterations stopped (stack \\stackL{}; three iterations pooled per round, four "
        "proposals each). $\\dbar$: paired utility difference to $H_t$ on fresh screening cases (points); Worse: screening "
        "$p\\geq0.95$ (below $H_t$ at one-sided level 0.05); SL: shortlisted; Conf.: forwarded to confirmation; Acc.: "
        "accepted; Med.: median $\\dbar$; $u(H_t)$: local utility of $H_t=H_0$. Bottom: the forwarded candidates, "
        "$\\dbar$ ($p$) on screening and on fresh confirmation data, and failed/total guards; each also failed "
        "$p<0.05$ and $\\dbar\\geq\\delta$. All proposals and guards: Appendix~\\ref{app:gates}.}",
        "    \\label{tab:rsi_rounds}",
        "    \\renewcommand{\\arraystretch}{0.95}",
        "    \\centering \\footnotesize \\setlength{\\tabcolsep}{2.6pt}",
        "    \\begin{tabular}{lrrrrrrrr}",
        "        \\toprule",
        "        \\textbf{Rd} & \\textbf{Prop.} & $\\dbar{<}0$ & \\textbf{Worse} & \\textbf{SL} & \\textbf{Conf.} & "
        "\\textbf{Acc.} & \\textbf{Med.} & $u(H_t)$ \\\\",
    ]
    for bench, name, tag in BENCHES:
        util = "$u=\\covsel$" if bench == "maque" else "$u=\\uHB$"
        t.append("        \\midrule")
        t.append(f"        \\multicolumn{{9}}{{l}}{{\\textit{{{name}}} ({util}, $n_s={facts['Ns' + tag]}$)}} \\\\")
        for label, s in per_bench[bench]:
            if label == "All":
                t.append("        \\cmidrule(lr){1-9}")
            t.append("        " + " & ".join([
                label, str(s["proposed"]), str(s["neg"]), str(s["worse"]), str(s["shortlisted"]), str(s["confirmed"]),
                str(s["accepted"]), pts(s["median"]), f"{100 * st.mean(s['cur']):.1f}"]) + " \\\\")
    t += ["        \\bottomrule", "    \\end{tabular}", "    \\par\\smallskip",
          "    \\begin{tabular}{llrrc}",
          "        \\toprule",
          "        \\textbf{Run} & \\textbf{Edit} & \\textbf{Screen} & \\textbf{Confirm} & \\textbf{Guards} \\\\",
          "        \\midrule"]
    for r in conf_rows:
        t.append("        " + " & ".join([f"{r['short']} {r['seed']} r{r['round']}", r["edit"], r["screen"], r["confirm"],
                                         f"{len(r['failed'])}/{r['n_guards']}"]) + " \\\\")
    t += ["        \\bottomrule", "    \\end{tabular}", "\\end{table}"]
    with open(OUT_TABLE, "w") as f:
        f.write("\n".join(t) + "\n")

    # ---------------------------------------------------------------- macros
    m = hdr + ["% Every number below is quoted in the text as \\rsi<Name>{}; regenerate rather than edit."]
    m += [f"\\newcommand{{\\rsi{k}}}{{{v}}}" for k, v in facts.items()]
    with open(OUT_FACTS, "w") as f:
        f.write("\n".join(m) + "\n")
    print(f"wrote {os.path.normpath(OUT_TABLE)} and {os.path.normpath(OUT_FACTS)}: {tot['proposed']} proposals, "
          f"{tot['screened']} screened, {tot['neg']} below H_t, {tot['worse']} worse at 0.05, {tot['shortlisted']} "
          f"shortlisted, {tot['confirmed']} confirmed, {tot['accepted']} accepted")


if __name__ == "__main__":
    main()
