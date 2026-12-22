"""Write tables/gate_stats.tex: per-proposal gate statistics of the harness-RSI iterations.

Reads the compiled gate statistics of hrsi/gate_report.py (RAID runs/hrsi/gate_stats/proposals.csv and summary.json,
amendment Am37) and copies them into a LaTeX table, one row per proposal. A benchmark enters the table only when every
one of its iterations is frozen; until then it is a \\todo line. If gate_stats/ was compiled before a benchmark's
iterations froze (gate_report.py is rerun only by test phase 3) but every run directory of that benchmark now has
frozen.json, the rows are read directly from the run ledgers (<run>/edits.jsonl, rounds.jsonl), field by field as
hrsi/gate_report.py.proposal_row does. Read-only: standard library, no model, GPU or API call; nothing is written to RAID.

    $(PY) -I figures/src/gate_table.py [GATE_STATS_DIR]      (run from docs/paper/acl_hrsi; `make gates`)
"""
import csv
import hashlib
import json
import os
import sys

DEFAULT_DIR = "/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/hrsi/gate_stats"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tables", "gate_stats.tex")
BENCHES = [("healthbench", "HealthBench"), ("maque", "MAQuE")]
SEEDS = [6221, 1731, 9083]
TYPES = {"rule_add": "rule add", "rule_edit": "rule edit", "rule_delete": "rule del.", "rule_merge": "rule merge",
         "prompt_edit": "prompt", "workflow_set": "workflow", "bank_refresh": "bank"}
GUARDS = {"s": "$s$", "axis_accuracy": "acc.", "neg_hit_rate": "neg.", "failed": "fail", "correct": "acc.",
          "p_true": "$p_L$", "cov_sel": "cov.", "hit_rate": "hit", "multi_q": "multi", "n_questions": "\\#Q",
          "turn_fail_rate": "fail", "adherence": "adh.", "coherence": "coh.", "clarity": "cla.", "empathy": "emp."}
GUARD_NAMES = {  # per benchmark, keyed by the raw guard name of protocol_v1.json gate.guards
    "healthbench": {"s": "unpenalized local score", "axis_accuracy": "accuracy axis", "neg_hit_rate": "met negative items",
                    "failed": "failed replies"},
    "maque": {"correct": "reader accuracy", "p_true": "reader posterior of the true diagnosis", "cov_sel": "$\\covsel$",
              "hit_rate": "share of questions that elicit a fact", "multi_q": "multi-question rate",
              "n_questions": "number of questions", "turn_fail_rate": "failed turns", "adherence": "adherence",
              "coherence": "coherence", "clarity": "clarity", "empathy": "empathy"},
}
DECISIONS = {"rejected_screening": "screen", "shortlisted_not_best": "not best", "static_reject": "static",
             "rejected_confirmation": "confirm", "accepted": "\\textbf{accepted}"}
UTILITY = {"healthbench": "$u=s-2.94\\times10^{-5}(\\ell-2000)$ under the \\stackL{} grader",
           "maque": "$u=\\covsel$"}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pts(x):  # utility difference or SD in points (x 100)
    return "--" if x in ("", None) else f"{100 * float(x):.2f}".replace("-", "$-$")


def pval(x):
    if x in ("", None):
        return "--"
    v = float(x)
    return "$<$0.001" if v < 0.001 else f"{v:.3f}"


def guards(row):
    if not row["confirm_n"]:
        return "--"
    names = [g.strip() for g in row["guards_failed"].split(";") if g.strip()]
    return ", ".join(GUARDS.get(g, g.replace("_", "\\_")) for g in names) or "none"


def decision(row):
    d = DECISIONS.get(row["decision"], row["decision"].replace("_", " "))
    if row["decision"] == "static_reject" and row["static_fail"]:
        d += f" ({row['static_fail'].split(':')[0].strip()})"
    return d


def plural(n, word):
    return f"{n} {word}" + ("" if n == 1 else "s")


def caption_counts(runs):
    total = sum(r["proposals"] for r in runs)
    by = {}
    for r in runs:
        for k, v in r["by_decision"].items():
            by[k] = by.get(k, 0) + v
    rounds = sorted({r["rounds"] for r in runs})
    order = [("rejected_screening", "rejected at screening"), ("shortlisted_not_best", "shortlisted but not forwarded"),
             ("static_reject", "failed a static check"), ("rejected_confirmation", "rejected at confirmation")]
    parts = [f"{by[k]} {t}" for k, t in order if by.get(k)]
    acc = sum(len(r["accepted_rounds"]) for r in runs)
    rnd = (f"of {rounds[0]} rounds each" if len(rounds) == 1
           else "of " + "/".join(str(r["rounds"]) for r in runs) + " rounds")
    return (f"{plural(len(runs), 'iteration')} {rnd}; {plural(total, 'proposal')}: " + ", ".join(parts)
            + f"; {acc} accepted")


def legend(rows, bench):
    seen = []
    for r in rows:
        if r["confirm_n"]:
            for g in (x.strip() for x in r["guards_failed"].split(";")):
                if g and g not in seen:
                    seen.append(g)
    return "; ".join(f"{GUARDS.get(g, g)}: {GUARD_NAMES[bench].get(g, g.replace('_', ' '))}" for g in seen)


def table(bench, name, rows, runs, label, pending):
    out = []
    leg = legend(rows, bench)
    out.append("\\begin{table*}[t]")
    out.append(f"    \\caption{{Gate statistics of every {name} proposal ({caption_counts(runs)}). "
               f"Screening on $n_s$ fresh $\\Tscr$ cases and confirmation on $n_c$ fresh $\\Vconf$ cases: mean paired "
               f"utility difference $\\dbar$ and its SD in points ({UTILITY[bench]}, $\\times100$), one-sided sign-flip "
               f"permutation $p$; SL: shortlisted ($\\dbar>0$, $p<0.20$). Failed guards: one-sided 95\\% bound below "
               f"the margin" + (f" ({leg})" if leg else "") + ". Decision: the stage at which the proposal stopped.}")
    out.append(f"    \\label{{{label}}}")
    out.append("    \\renewcommand{\\arraystretch}{0.95}")
    out.append("    \\centering \\scriptsize \\setlength{\\tabcolsep}{3.2pt}")
    out.append("    \\begin{tabular}{rrllcrrrrcrrrll}")
    out.append("        \\toprule")
    out.append("        & & & & & \\multicolumn{5}{c}{\\textbf{Screening}} & \\multicolumn{3}{c}{\\textbf{Confirmation}} & & \\\\")
    out.append("        \\cmidrule(lr){6-10}\\cmidrule(lr){11-13}")
    out.append("        \\textbf{Seed} & \\textbf{Rd} & \\textbf{Cand.} & \\textbf{Type} & \\textbf{Cat.} & $n_s$ & $\\dbar$ "
               "& SD & $p$ & SL & $n_c$ & $\\dbar$ & $p$ & \\textbf{Failed guards} & \\textbf{Decision} \\\\")
    out.append("        \\midrule")
    last_seed = None
    for seed in SEEDS:
        srows = [r for r in rows if int(r["seed"]) == seed]
        if not srows:
            continue
        if last_seed is not None:
            out.append("        \\midrule")
        last_round = None
        for i, r in enumerate(srows):
            cells = [
                str(seed) if i == 0 else "",
                r["round"] if r["round"] != last_round else "",
                r["name"],
                TYPES.get(r["type"], r["type"].replace("_", " ")),
                r["category"] or "--",
                r["screen_n"] or "--",
                pts(r["screen_d_bar"]),
                pts(r["screen_sd_d"]),
                pval(r["screen_p"]),
                "yes" if r["shortlisted"] == "True" else "",
                r["confirm_n"] or "--",
                pts(r["confirm_d_bar"]),
                pval(r["confirm_p"]),
                guards(r),
                decision(r),
            ]
            last_round = r["round"]
            out.append("        " + " & ".join(cells) + " \\\\")
        last_seed = seed
    out.append("        \\bottomrule")
    out.append("    \\end{tabular}")
    if pending:
        out.append("    \\par\\smallskip\\raggedright\\scriptsize " + " ".join(
            f"{n}: \\todo{{iterations still running; rows are added by \\texttt{{make gates}} once every {n} "
            f"iteration has frozen}}." for n in pending))
    out.append("\\end{table*}")
    return out


def _str(v):  # proposals.csv writes None as "" and booleans as "True" / "False"
    return "" if v is None else str(v)


def ledger_rows(runs_dir, bench):
    """(rows, run summaries, source paths) from the frozen run ledgers, or None if a run is missing or not frozen."""
    rows, runs, sources = [], [], []
    for seed in SEEDS:
        run = os.path.join(runs_dir, f"{bench}-rsi-s{seed}")
        paths = [os.path.join(run, f) for f in ("frozen.json", "edits.jsonl", "rounds.jsonl")]
        if not all(os.path.exists(p) for p in paths):
            return None
        edits = [json.loads(x) for x in open(paths[1]) if x.strip()]
        rounds = [json.loads(x) for x in open(paths[2]) if x.strip()]
        for e in edits:
            sc, cf = e.get("screen") or {}, e.get("confirm") or {}
            rows.append({"bench": bench, "seed": str(seed), "round": str(e.get("round")), "name": e.get("name"),
                         "type": e.get("type") or "", "category": e.get("category") or "",
                         "static_fail": "; ".join(map(str, e.get("static_fail") or [])),
                         "screen_n": _str(sc.get("n")), "screen_d_bar": _str(sc.get("d_bar")),
                         "screen_sd_d": _str(sc.get("sd_d")), "screen_p": _str(sc.get("p")),
                         "shortlisted": _str(sc.get("shortlisted")), "confirm_n": _str(cf.get("n")),
                         "confirm_d_bar": _str(cf.get("d_bar")), "confirm_p": _str(cf.get("p")),
                         "guards_failed": "; ".join(g["metric"] for g in (e.get("guards") or []) if not g.get("pass")),
                         "decision": e.get("decision") or ""})
        by = {}
        for e in edits:
            by[e.get("decision")] = by.get(e.get("decision"), 0) + 1
        runs.append({"bench": bench, "seed": seed, "rounds": len(rounds), "frozen": True, "proposals": len(edits),
                     "by_decision": by, "accepted_rounds": [r["round"] for r in rounds if r.get("accepted")]})
        sources += paths
    return rows, runs, sources


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DIR
    csv_path, sum_path = os.path.join(src, "proposals.csv"), os.path.join(src, "summary.json")
    summary = json.load(open(sum_path))
    rows = list(csv.DictReader(open(csv_path, newline="")))
    runs_by = {b: [r for r in summary["runs"] if r["bench"] == b] for b, _ in BENCHES}
    ready = [(b, n) for b, n in BENCHES if runs_by[b] and all(r["frozen"] for r in runs_by[b])]
    from_ledgers = {}
    runs_dir = os.path.dirname(os.path.normpath(src))
    for b, n in BENCHES:
        if (b, n) not in ready and (got := ledger_rows(runs_dir, b)) is not None:
            from_ledgers[b] = got
            rows = [r for r in rows if r["bench"] != b] + got[0]
            runs_by[b] = got[1]
            ready.append((b, n))
    ready = [(b, n) for b, n in BENCHES if (b, n) in ready]
    pending = [n for b, n in BENCHES if (b, n) not in ready]
    lines = [
        "% GENERATED by figures/src/gate_table.py (make gates); do not edit by hand.",
        f"% Source: {csv_path} (sha256 {sha256(csv_path)})",
        f"%         {sum_path} (sha256 {sha256(sum_path)}, written_at {summary.get('written_at')})",
        "% compiled by hrsi/gate_report.py from <run>/edits.jsonl and r<NN>/decision.json (amendment Am37).",
    ]
    for b, (_, _, paths) in from_ledgers.items():
        lines.append(f"% {b}: gate_stats/ predates the freeze of its iterations; rows read from the frozen run ledgers:")
        lines += [f"%   {p} (sha256 {sha256(p)})" for p in paths]
    lines.append("% Only benchmarks whose iterations are all frozen are listed.")
    if not ready:
        lines.append("\\todo{Gate statistics: no benchmark has finished iterating.}")
    for i, (bench, name) in enumerate(ready):
        brows = [r for r in rows if r["bench"] == bench]
        brows.sort(key=lambda r: (SEEDS.index(int(r["seed"])), int(r["round"]), r["name"]))
        label = "tab:gate_stats" if i == 0 else f"tab:gate_stats_{bench}"
        lines += table(bench, name, brows, runs_by[bench], label, pending if i == 0 else [])
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {os.path.normpath(OUT)}: " + ", ".join(
        f"{n} {sum(1 for r in rows if r['bench'] == b)} proposals" for b, n in ready) + (
        f"; pending: {', '.join(pending)}" if pending else ""))


if __name__ == "__main__":
    main()
