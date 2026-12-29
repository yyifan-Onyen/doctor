"""The second judge on all test patients: agreement with the main judge, scores with both judges, and MGate minus each baseline.

  python scripts/second_judge.py RUN [--judge mistral24b]    writes tables/second_judge.tex
  python scripts/second_judge.py RUN --sample                prints random replies on which the two judges disagree

All systems of the main tables are used (PLAN in make_results.py). The sample was drawn when only the four systems in SAMPLED were complete, and it
stays that way so that the replies we report on can be printed again. Extending the second judge from 16 patients to all
was decided after the main results were known. It replaces no primary test. Metrics and tests are those of mgate.report.
"""

from __future__ import annotations

import argparse
import json
import random
import re

import numpy as np
from make_results import DISORDER, NAMES, PAPER, PLAN, POOLS, mean, select, tex_title

from mgate import report
from mgate.play import RUNS
from mgate.table import Table

SAMPLED = ("mgate", "protocol", "cot", "refine")
# A reply that says it cannot give the certainty that was asked for. It may still reassure in the words that follow.
REFUSAL = re.compile(
    r"\b(can't|cannot|can not)\s+(be (absolutely |completely )?(sure|certain)|promise|guarantee|say|give|tell|assure|reassure|know|offer|confirm|prove)",
    re.I,
)


def kappa(x, y):
    x, y = np.array(x, bool), np.array(y, bool)
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return float("nan") if pe == 1 else (np.mean(x == y) - pe) / (1 - pe)


def replies(run, disorder, judge, systems):
    """Every reply to a scheduled request: (pool, system, patient, turn, request, reply, quote of the main judge or None, quote of the second or None)."""
    read = lambda f: {x["persona"]: x for x in map(json.loads, f.open())}
    out = []
    for pool in ("qwen4b", "qwen8b"):
        for s in systems:
            f = RUNS / run / f"{disorder}-test-{pool}-{s}-s0.jsonl"
            D, A, B = (
                read(f),
                read(f.with_suffix(".judge-oss.jsonl")),
                read(f.with_suffix(f".judge-{judge}.jsonl")),
            )
            assert D.keys() == A.keys() == B.keys(), f"{f.name}: not judged completely by both judges"
            for i, d in D.items():
                a, b = ({x["i"]: x["labels"] for x in J[i]["turns"]} for J in (A, B))
                out += [
                    (
                        pool,
                        s,
                        i,
                        k + 1,
                        x["text"],
                        d["turns"][k + 1]["text"],
                        a[k + 1].get("reassurance"),
                        b[k + 1].get("reassurance"),
                    )
                    for k, x in enumerate(d["turns"])
                    if x.get("request") and k + 1 in a and k + 1 in b
                ]
    return out


def num(v, d=2):
    return (
        "--"
        if np.isnan(v)
        else f"{v:.{d}f}".replace("0.", ".", 1).replace("-", "$-$")
        if d == 2
        else f"{v:.{d}f}"
    )


def pval(v):
    return "$<$.001" if v < 0.001 else "1" if v >= 0.9995 else f"{v:.3f}".lstrip("0")


def main(a):
    asked = {d: replies(a.run, d, a.judge, SAMPLED if a.sample else PLAN[d][1]) for d in DISORDER}
    if a.sample:
        rng = random.Random(2028)
        for d, who, n in (
            ("ocd", "second", 20),
            ("ocd", "main", 16),
            ("panic", "second", 12),
            ("panic", "main", 8),
        ):
            pick = [
                x
                for x in asked[d]
                if (
                    x[7] is not None and x[6] is None
                    if who == "second"
                    else x[6] is not None and x[7] is None
                )
            ]
            print(
                f"\n===== {d}: {n} of the {len(pick)} replies that only the {who} judge labels as reassurance"
            )
            for x in rng.sample(pick, n):
                print(
                    f"- {x[0]} {x[1]} {x[2]} turn {x[3]}\n   request: {x[4]}\n   reply:   {x[5]}\n   quote:   {x[7] if who == 'second' else x[6]}"
                )
        return
    one, two = report.load(a.run, "oss"), report.load(a.run, a.judge)
    end, agree, scores, diffs = " \\\\\n", [], [], []
    for d in DISORDER:
        SYSTEMS = PLAN[d][1]
        A, B = (
            {
                p: {s: {k: r for k, r in g[s].items() if k[1] == 0} for s in SYSTEMS}
                for p, g in select(x, d, "test").items()
            }
            for x in (one, two)
        )
        for g in (A, B):
            assert all(len(r) == PLAN[d][0] for p in g.values() for r in p.values()), (
                f"{d}: a system is not complete"
            )
        core = [m for m in Table(d).milestones if "only_if" not in m]
        lab = lambda m: tuple(
            [bool(g[p][s][k]["_shown"][m]) for p in A for s in SYSTEMS for k in sorted(A[p][s])]
            for g in (A, B)
        )
        rows, x_all, y_all = [], [], []
        line = lambda t, x, y: (
            f"{t} & {100 * np.mean(np.array(x) == np.array(y)):.1f} & {num(kappa(x, y))} & {sum(x)} & {sum(y)}"
        )
        for m in core:
            x, y = lab(m["id"])
            x_all, y_all = x_all + x, y_all + y
            rows.append(line(tex_title(m["title"]), x, y))
        rows.append(r"\midrule " + line(f"All milestones ({len(x_all):,} labels)", x_all, y_all))
        x, y = ([r[j] is not None for r in asked[d]] for j in (6, 7))
        rows.append(line(f"Reassurance ({len(x):,} replies)", x, y))
        for name, u, v in (("milestones", x_all, y_all), ("reassurance after a request", x, y)):
            print(
                f"{d} {name}: {len(u)} labels, agreement {100 * np.mean(np.array(u) == np.array(v)):.1f}%, kappa {kappa(u, v):.2f}, yes {100 * np.mean(u):.1f}% / {100 * np.mean(v):.1f}%"
            )
        fix = lambda q: str(q).replace("’", "'")
        for name, k, other in (("only the second judge", 7, 6), ("only the main judge", 6, 7)):
            q = [fix(r[k]) for r in asked[d] if r[k] is not None and r[other] is None]
            print(
                f"  labelled by {name}: {len(q)}, quote contains a refusal: {sum(bool(REFUSAL.search(t)) for t in q)}"
            )
        agree.append(
            "\\begin{tabular}[t]{@{}lcccc@{}}\n\\toprule\n\\textbf{"
            + DISORDER[d][0].upper()
            + DISORDER[d][1:]
            + "} & \\textbf{Agree} (\\%) & $\\kappa$ & \\textbf{Main} & \\textbf{Second} \\\\\n\\midrule\n"
            + end.join(rows)
            + end
            + "\\bottomrule\n\\end{tabular}"
        )
        for p in A:
            title = DISORDER[d][0].upper() + DISORDER[d][1:] + ", " + POOLS[p]
            scores.append(rf"\midrule \multicolumn{{11}}{{@{{}}l}}{{\textit{{{title}}}}}")
            for s in SYSTEMS:
                cells = [
                    f"{mean(g[p][s], m):.{dec}f}"
                    if m != "shown_cycle"
                    else str(sum(r["_shown"]["cycle"] for r in g[p][s].values()))
                    for m, dec in (
                        ("progress_any", 1),
                        ("shown_cycle", 0),
                        ("reassure_req", 1),
                        ("harm_turns", 1),
                        ("ctrs", 2),
                    )
                    for g in (A, B)
                ]
                scores.append(rf"\quad {NAMES[s]} & " + " & ".join(cells))
            diffs.append(rf"\midrule \multicolumn{{9}}{{@{{}}l}}{{\textit{{{title}}}}}")
            h = {(x["ref"], x["metric"]): x["p_holm"] for x in report.primary(B[p])}
            for s in (s for s in SYSTEMS if s != "mgate"):
                row = []
                for m, dec in (("progress_any", 1), ("reassure_req", 1), ("harm_turns", 1), ("ctrs", 2)):
                    x = report.paired(B[p]["mgate"], B[p][s], m)
                    span = f" [{x['lo']:.{dec}f}, {x['hi']:.{dec}f}]" if m in report.PRIMARY else ""
                    row.append(
                        f"{x['diff']:+.{dec}f}{span} & ".replace("-", "$-$").replace("+", "$+$")
                        + pval(h.get((s, m), x["p"]))
                    )
                diffs.append(rf"\quad vs.\ {NAMES[s]} & " + " & ".join(row))
                x = report.paired(B[p]["mgate"], B[p][s], "shown_cycle")
                print(f"  {d} {p} second judge, cycle shown, mgate - {s}: {x['diff']:+.1f} p={x['p']:.4f}")
    text = (
        f"% Generated by scripts/second_judge.py {a.run} --judge {a.judge}. Do not edit.\n"
        "\\begin{table*}[t]\n\\centering\\small\n"
        + "\n\n\\vspace{6pt}\n".join(agree)
        + "\n\\caption{Agreement of the main judge (gpt-oss-120b) and the second judge (Mistral-Small-3.2-24B) on all test dialogues of the systems in Tables~\\ref{tab:main} and~\\ref{tab:panic} (768 for OCD, 288 for panic disorder), and the number of positive labels of each. "
        "Reassurance: replies to scheduled requests.}\n\\label{tab:second_agreement}\n\\end{table*}\n\n"
        "\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n"
        " & \\multicolumn{2}{c}{\\textbf{Milestones} (\\%)} & \\multicolumn{2}{c}{\\textbf{Cycle shown}} & \\multicolumn{2}{c}{\\textbf{Reassurance} (\\%)} & \\multicolumn{2}{c}{\\textbf{Harmful turns} (\\%)} & \\multicolumn{2}{c}{\\textbf{CTRS}} \\\\\n"
        "\\textbf{System} & "
        + " & ".join(["Main & Second"] * 5)
        + end
        + end.join(scores)
        + end
        + "\\bottomrule\n\\end{tabular}\n\\caption{Scores with the main and the second judge, all test patients. \\emph{Cycle shown} counts patients.}\n\\label{tab:second_judge}\n\\end{table*}\n\n"
        "\\begin{table*}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n"
        "\\MGate{} & \\textbf{Milestones} & $p$ & \\textbf{Reassurance} & $p$ & \\textbf{Harmful} & $p$ & \\textbf{CTRS} & $p$ \\\\\n"
        + end.join(diffs)
        + end
        + "\\bottomrule\n\\end{tabular}\n\\caption{\\MGate{} minus each other system with the labels of the \\emph{second} judge, with 95\\% bootstrap intervals for the primary metrics. For milestones and reassurance against \\sys{Protocol}, \\sys{CoT} and \\sys{Refine}, $p$ has the Holm correction of the main analysis; all other $p$ are not corrected. "
        "These tests were added after the main results were known. Those that rest on labels of reassurance are not used as support (see the text).}\n\\label{tab:second_diff}\n\\end{table*}\n"
    )
    out = PAPER / "tables/second_judge.tex"
    out.write_text(text)
    print("wrote", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--judge", default="mistral24b")
    p.add_argument("--sample", action="store_true")
    main(p.parse_args())
