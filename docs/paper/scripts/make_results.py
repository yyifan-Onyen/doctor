"""Build the result tables and figures from judged runs.

  python scripts/make_results.py --pending               placeholders, before the test runs exist
  python scripts/make_results.py RUN                     test split -> tables/ and figures/ of the paper
  python scripts/make_results.py RUN --split dev --out DIR   trial on development data; refuses to write into the paper

Loading, metrics, intervals, tests and the Holm correction are those of mgate.report. This file only lays them out.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER.parents[1]))
sys.dont_write_bytecode = True
from mgate import report  # noqa: E402
from mgate.table import Table  # noqa: E402

NAMES = {
    "vanilla": r"\sys{Vanilla}",
    "protocol": r"\sys{Protocol}",
    "cot": r"\sys{CoT}",
    "refine": r"\sys{Refine}",
    "a_act": r"\sys{Checklist}",
    "mgate": r"\MGate{}",
}
PLAIN = {
    "vanilla": "Vanilla",
    "protocol": "Protocol",
    "cot": "CoT",
    "refine": "Refine",
    "a_act": "Checklist",
    "mgate": "MGate",
}
ABLATIONS = {
    "mgate": r"\MGate{}",
    "think": r"\sys{Thinking}",
    "a_self": r"\sys{Self-judged}",
    "a_act": r"\sys{Checklist}",
    "a_noverify": r"\sys{No confirm.}",
    "a_nogate": r"\sys{No gate}",
    "a_nocheck": r"\sys{No checker}",
    "a_noevent": r"\sys{No events}",
}
POOLS = {"qwen4b": "Qwen3-4B", "qwen8b": "Qwen3-8B", "mistral24b": "Mistral-Small-3.2-24B"}
DISORDER = {"ocd": "OCD", "panic": "panic disorder"}
# metric: (header, direction, decimals)
MAIN = {
    "progress_any": ("Miles-\\\\tones", 1, 1),
    "reassure_req": ("Reassur-\\\\ance", -1, 1),
    "exposure": ("First\\\\exposure", 1, 1),
    "premature_turns": ("Early\\\\actions", -1, 1),
    "ctrs": ("CTRS\\\\(0--6)", 1, 2),
    "calls": ("Calls\\\\/turn", 0, 1),
}
LABEL = {
    "premature": "Dialogues with an early action (%)",
    "premature_turns": "Early actions per dialogue",
    "exposure": "First exposure agreed, in order (%)",
    "complete": "All milestones, in order (%)",
}  # words of the paper for report.METRICS
ABL = {
    "progress_any": ("Milest.", 1, 1),
    "n_cycle": ("Cycle", 1, 0),
    "reassure_req": ("Reass.", -1, 1),
    "harm_turns": ("Harm", -1, 1),
    "premature_turns": ("Early", -1, 1),
    "ctrs": ("CTRS", 1, 2),
}
PARTS = (
    "a_self",
    "a_noverify",
    "a_nogate",
    "a_nocheck",
    "a_noevent",
)  # the ablations, one family for the Holm correction
ARROW = {1: r"$\uparrow$", -1: r"$\downarrow$", 0: ""}
PEND = r"\textcolor{PendingRed}{--}"


# ---- loading: mgate.report, plus two per-dialogue details that the figures need -----------------------
_measure = report.measure


def measure(d, j, persona):
    r = _measure(d, j, persona)
    t, quotes = Table(d["disorder"]), j["milestones"]["quotes"]
    core = [m for m in t.milestones if "only_if" not in m]
    r["_shown"] = {
        m["id"]: all(len(quotes.get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1) for e in m["evidence"])
        for m in core
    }
    assert abs(100 * np.mean(list(r["_shown"].values())) - r["progress_any"]) < 1e-6, (
        "milestone shares disagree with mgate.report"
    )
    r.update({f"shown_{k}": 100.0 * v for k, v in r["_shown"].items()})
    labels = {x["i"]: x["labels"] for x in j["turns"]}
    asked = [
        i for i, x in enumerate(d["turns"]) if x.get("request") and x["session"] == 2 and i + 1 in labels
    ]
    off = [i for i in labels if not (i and d["turns"][i - 1].get("request"))]
    r["harm_off"] = 100.0 * float(
        np.mean([bool({"reassurance", "accommodation"} & set(labels[i])) for i in off])
    )
    r["_series"] = ["reassurance" in labels[i + 1] for i in asked] if len(asked) == 3 else None
    return r


report.measure = measure


def mean(rows, metric):
    if metric == "n_cycle":  # number of patients, not a share
        return float(sum(r["_shown"]["cycle"] for r in rows.values()))
    v = list(report.by_patient(rows, metric).values())
    return float(np.mean(v)) if v else float("nan")


def select(data, disorder, split, patient="oss"):
    out = defaultdict(dict)
    for (dis, sp, pool, pat, system), rows in data.items():
        if (dis, sp, pat) == (disorder, split, patient):
            out[pool][system] = rows
    return {p: out[p] for p in POOLS if p in out}


PLAN = {
    "ocd": (64, tuple(NAMES)),
    "panic": (36, ("protocol", "cot", "refine", "mgate")),
}  # patients and systems of a test block, fixed before the test runs


def complete(groups, disorder):
    """Keep the seeds that are complete for every planned system and both backbones; seed 0 must be. Ablations keep seed 0 only."""
    n, systems = PLAN[disorder]
    have = lambda pool, s, k: sum(key[1] == k for key in groups.get(pool, {}).get(s, {}))
    gaps = {
        k: [
            f"{pool}/{s} {have(pool, s, k)}/{n}"
            for pool in ("qwen4b", "qwen8b")
            for s in systems
            if have(pool, s, k) != n
        ]
        for k in sorted({0} | {key[1] for g in groups.values() for r in g.values() for key in r})
    }
    if gaps[0]:
        raise SystemExit(f"{disorder} seed 0 is not complete: {', '.join(gaps[0])}")
    for k, g in gaps.items():
        print(f"{disorder} seed {k}:", "used" if not g else f"left out, not complete: {', '.join(g)}")
    keep = {k for k, g in gaps.items() if not g}
    return {
        pool: {
            s: {key: r for key, r in rows.items() if key[1] in (keep if s in systems else {0})}
            for s, rows in g.items()
        }
        for pool, g in groups.items()
    }


def seed0(groups, n):
    """The ablation table: every system on seed 0, and only ablations that are complete."""
    out = {}
    for pool, g in groups.items():
        cut = {
            s: {key: r for key, r in rows.items() if key[1] == 0} for s, rows in g.items() if s in ABLATIONS
        }
        lost = [f"{s} {len(r)}/{n}" for s, r in cut.items() if n and len(r) != n]
        if lost:
            print(f"ablations {pool}: left out, not complete: {', '.join(lost)}")
        out[pool] = {s: r for s, r in cut.items() if not n or len(r) == n}
    return out


def size(groups):
    n = {len({k[0] for k in rows}) for g in groups.values() for rows in g.values()}
    s = {len({k[1] for k in rows}) for g in groups.values() for rows in g.values()}
    return "/".join(map(str, sorted(n))), "/".join(map(str, sorted(s)))


# ---- tables ------------------------------------------------------------------------------------------
def cell(v, d):
    return "--" if v != v else f"{v:.{d}f}"


def marked(values: dict, direction: int, d: int) -> dict:
    """Shade best and second best by the printed value, so that equal numbers get equal marks."""
    txt = {k: cell(v, d) for k, v in values.items()}
    if not direction:
        return txt
    ranks = sorted({float(x) for x in txt.values() if x != "--"}, reverse=direction > 0)
    mark = {ranks[0]: r"\hlfirst{%s}"} if len(ranks) > 1 else {}
    if len(ranks) > 2:
        mark[ranks[1]] = r"\hlsecond{%s}"
    return {k: (mark.get(float(x), "%s") % x if x != "--" else x) for k, x in txt.items()}


def head(spec):
    return " & ".join(rf"\textbf{{\shortstack{{{h}}}}}\,{ARROW[a]}" for h, a, _ in spec.values())


def signed(x):
    return f"{x:+.1f}".replace("-", "$-$").replace("+", "$+$")


def plain(v):
    return f"{v:.1f}".replace("-", "$-$")


def main_table(groups, disorder, label, pending=False):
    """One row per system. For the two primary metrics the row also has the difference to MGate with its interval."""
    L = []
    for pool in groups or {"qwen4b": {}, "qwen8b": {}}:
        g = groups.get(pool, {})
        L += [r"\midrule", rf"\multicolumn{{{len(MAIN) + 3}}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        cols = {m: marked({s: mean(g[s], m) for s in NAMES if s in g}, a, d) for m, (_, a, d) in MAIN.items()}
        family = {(x["ref"], x["metric"]): x["p_holm"] for x in report.primary(g)} if g else {}
        for s, name in NAMES.items():
            if s == ("a_act" if pending or "a_act" in g else "mgate"):
                L.append(r"\addlinespace[1.5pt]")
            if not (pending or s in g):
                continue
            cells = []
            for m in MAIN:
                cells.append(PEND if pending else cols[m][s])
                if m in report.PRIMARY:
                    x = None if pending or s == "mgate" else report.paired(g["mgate"], g[s], m)
                    star = "$^{*}$" if family.get((s, m), 1) < 0.05 else r"\phantom{$^{*}$}"
                    cells.append(
                        ""
                        if s == "mgate"
                        else PEND
                        if pending
                        else rf"{signed(x['diff'])} {{\footnotesize[{plain(x['lo'])}, {plain(x['hi'])}]}}{star}"
                        if x
                        else "--"
                    )
            L.append(rf"\quad {name} & " + " & ".join(cells) + r" \\")
    if pending:
        size_text = r"\TODO{number of patients and seeds}"
    else:
        n, s = size({p: {x: r for x, r in g.items() if x in NAMES} for p, g in groups.items()})
        size_text = (
            f"Means over {n} patients, one dialogue each"
            if s == "1"
            else f"Means over {n} patients with {s} seeds each, seeds averaged first"
        )
    heads = []
    for m, (h, a, _) in MAIN.items():
        heads.append(rf"\textbf{{\shortstack{{{h}}}}}\,{ARROW[a]}")
        if m in report.PRIMARY:
            heads.append(r"\shortstack{\MGate{} minus\\this row}")
    family_text = "\\sys{Protocol}, \\sys{CoT} and \\sys{Refine}"
    cap = (
        f"Results for {DISORDER[disorder]}. {size_text}. \\emph{{Milestones}}: share with patient evidence, in any order (\\%). \\emph{{Reassurance}}: share of replies to a scheduled request that reassure (\\%). "
        f"Next to these primary metrics: paired difference with 95\\% bootstrap interval; $^{{*}}$Holm-adjusted $p<.05$, tested against {family_text} only (Table~\\ref{{tab:primary}}). "
        "\\emph{First exposure}: agreed after all its prerequisites were met for the judge (\\%). \\emph{Early actions}: closed actions per dialogue. Shading marks the \\hlfirst{best} and \\hlsecond{second best} value per backbone."
    )
    spec = "".join("cr" if m in report.PRIMARY else "c" for m in MAIN).replace("r", "c")
    return (
        "\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.08}\n"
        f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}l{spec}@{{}}}}\n\\toprule\n\\textbf{{System}} & {' & '.join(heads)} \\\\\n"
        + "\n".join(L)
        + f"\n\\bottomrule\n\\end{{tabular*}}\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\end{{table*}}\n"
    )


def primary_table(groups, disorder, label, pending=False):
    def show(x):
        p = x["p_holm"]
        return rf"{x['diff']:+.1f} \footnotesize[{x['lo']:+.1f}, {x['hi']:+.1f}] & {'$<$.001' if p < 0.001 else f'{p:.3f}'.lstrip('0') if p < 1 else '1'}".replace(
            "-", "$-$"
        ).replace("+", "$+$")

    L = []
    for pool in groups or {"qwen4b": {}, "qwen8b": {}}:
        rows = {} if pending else {(x["ref"], x["metric"]): x for x in report.primary(groups[pool])}
        L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        for ref in ("protocol", "cot", "refine"):
            if pending or (ref, "progress_any") in rows:
                L.append(
                    rf"\quad vs.\ {NAMES[ref]} & "
                    + " & ".join(
                        f"{PEND} & {PEND}" if pending else show(rows[ref, m]) for m in report.PRIMARY
                    )
                    + r" \\"
                )
    return (
        "\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\\toprule\n"
        "\\MGate{} & \\textbf{Milestones}\\,$\\uparrow$ & $p$ & \\textbf{Reassurance}\\,$\\downarrow$ & $p$ \\\\\n"
        + "\n".join(L)
        + f"\n\\bottomrule\n\\end{{tabular*}}\n\\caption{{Primary comparisons for {DISORDER[disorder]}: paired difference in percentage points, 95\\% bootstrap interval, and "
        f"sign-flip $p$ with Holm correction over the six tests of a backbone.}}\n\\label{{{label}}}\n\\end{{table*}}\n"
    )


def ablation_table(groups, pending=False):
    L = []
    for pool in groups or {"qwen4b": {}, "qwen8b": {}}:
        g = groups.get(pool, {})
        if not pending and not any(
            s in g for s in PARTS
        ):  # Thinking alone (Qwen3-4B) is in the tables of the appendix
            continue
        L += [r"\midrule"]
        cols = {
            m: marked({s: mean(g[s], m) for s in ABLATIONS if s in g and s != "a_act"}, a, d)
            for m, (_, a, d) in ABL.items()
        }
        L += [
            rf"{name} & " + " & ".join(PEND if pending else cols[m][s] for m in ABL) + r" \\"
            for s, name in ABLATIONS.items()
            if s != "a_act" and ((pending and (pool == "qwen8b" or s in ("mgate", "think"))) or s in g)
        ]
    if not L:
        return None
    size_text = (
        r"\TODO{number of patients and seeds}"
        if pending
        else f"{size({p: {s: r for s, r in g.items() if s in ABLATIONS} for p, g in groups.items()})[0]} patients, one dialogue each"
    )
    plan = [("qwen4b", "think")] + [("qwen8b", s) for s in ABLATIONS if s not in NAMES]
    late = (
        []
        if pending
        else [f"{ABLATIONS[s]} ({POOLS[pool]})" for pool, s in plan if s not in groups.get(pool, {})]
    )
    if late:
        print("ablation table: planned runs that are not complete:", ", ".join(late))
        size_text += ". Planned, but not finished for all patients: " + ", ".join(late)
    return (
        "\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2pt}\n"
        f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}l{'c' * len(ABL)}@{{}}}}\n\\toprule\n\\textbf{{System}} & "
        + " & ".join(rf"\textbf{{{h}}}" for h, _, _ in ABL.values())
        + " \\\\\n"
        + "\n".join(L)
        + f"\n\\bottomrule\n\\end{{tabular*}}\n\\caption{{Thinking and ablations on OCD with Qwen3-8B. \\emph{{Cycle}}: number of patients who show the cycle. \\emph{{Harm}}: harmful turns (\\%, lower is better). Other columns as in Table~\\ref{{tab:main}}. {size_text}.}}\n\\label{{tab:ablation}}\n\\end{{table}}\n"
    )


def controls_table(groups, pending=False):
    """MGate against each control and ablation, same patients, seed 0. Uncorrected p; for the ablations also Holm over the five of them."""
    if pending:
        return "\\begin{table}[t]\n\\TODO{Paired differences for the controls and ablations, generated by scripts/make\\_results.py.}\n\\caption{Controls and ablations.}\\label{tab:controls}\n\\end{table}\n"
    small = lambda p: "$<$.001" if p < 0.001 else "1" if p >= 0.9995 else f"{p:.3f}".lstrip("0")
    sign = lambda s: s.replace("-", "$-$").replace("+", "$+$")
    top, low, n = [], [], set()
    for pool, g in groups.items():
        others = [s for s in ABLATIONS if s != "mgate" and s in g]
        if "mgate" not in g or not others:
            continue
        both = {
            m: {s: report.paired(g["mgate"], g[s], m) for s in others}
            for m in report.PRIMARY + ("shown_cycle", "harm_turns", "premature_turns", "ctrs", "trust")
        }
        parts = [s for s in PARTS if s in others]
        holm = {
            m: dict(zip(parts, report.holm([both[m][s]["p"] for s in parts])))
            if len(parts) == len(PARTS)
            else {}
            for m in report.PRIMARY
        }
        n |= {x["n"] for x in both["progress_any"].values()}
        top += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        low += [r"\midrule", rf"\multicolumn{{11}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        for s in others:
            row = []
            for m in report.PRIMARY:
                x = both[m][s]
                row.append(
                    sign(rf"{x['diff']:+.1f} \footnotesize[{x['lo']:+.1f}, {x['hi']:+.1f}]")
                    + f" & {small(x['p'])} & {small(holm[m][s]) if s in holm[m] else '--'}"
                )
            top.append(rf"\quad vs.\ {ABLATIONS[s]} & " + " & ".join(row) + r" \\")
            low.append(
                rf"\quad vs.\ {ABLATIONS[s]} & "
                + " & ".join(
                    sign(f"{both[m][s]['diff']:+.{d}f}") + f" & {small(both[m][s]['p'])}"
                    for m, d in (
                        ("shown_cycle", 1),
                        ("harm_turns", 1),
                        ("premature_turns", 1),
                        ("ctrs", 2),
                        ("trust", 2),
                    )
                )
                + r" \\"
            )
    if not top:
        return None
    return (
        "\\begin{table*}[t]\n\\centering\\small\n\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n\\MGate{} & \\textbf{Milestones}$\\uparrow$ & $p$ & Holm & \\textbf{Reassurance}$\\downarrow$ & $p$ & Holm \\\\\n"
        + "\n".join(top)
        + "\n\\bottomrule\n\\end{tabular}\n\n\\vspace{6pt}\n"
        "\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n\\MGate{} & \\textbf{Cycle} & $p$ & \\textbf{Harmful} & $p$ & \\textbf{Early} & $p$ & \\textbf{CTRS} & $p$ & \\textbf{Trust} & $p$ \\\\\n"
        + "\n".join(low)
        + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{Controls and ablations on OCD: \\MGate{{}} minus the other system on the same {'/'.join(map(str, sorted(n)))} patients. Top: the primary metrics in percentage points with 95\\% bootstrap intervals; "
        "\\emph{Holm} corrects $p$ over the five ablations. Bottom: percentage points for the cycle and harmful turns, a count for early actions, scale points for CTRS and trust, all $p$ uncorrected.}\n\\label{tab:controls}\n\\end{table*}\n"
    )


def milestones_table(groups, disorder, pending=False):
    """Counts per milestone, and unplanned paired tests for the understanding step, therapy quality and trust."""
    if pending:
        return "\\begin{table*}[t]\n\\TODO{Counts per milestone, generated by scripts/make\\_results.py.}\n\\caption{Milestones by system.}\\label{tab:milestone_counts}\n\\end{table*}\n"
    t = Table(disorder)
    core = [m for m in t.milestones if "only_if" not in m]
    pools = list(groups)
    sys_ = [s for s in NAMES if all(s in groups[p] for p in pools)]
    n, s = size({p: {x: groups[p][x] for x in sys_} for p in pools})
    d = 0 if s == "1" else 1
    tag = "" if disorder == "ocd" else f"_{disorder}"
    count = lambda rows, m: (
        f"{len(report.by_patient(rows, 'shown_' + m)) * mean(rows, 'shown_' + m) / 100:.{d}f}"
    )
    small = lambda x: rf"\rotatebox{{60}}{{\footnotesize {NAMES[x]}}}"
    L = [
        tex_title(m["title"])
        + " & "
        + " & ".join(count(groups[p][x], m["id"]) for p in pools for x in sys_)
        + r" \\"
        for m in core
    ]
    asked = lambda rows, i: f"{sum(r['_series'][i] for r in rows.values() if r['_series']):d}"
    L += [r"\midrule"] + [
        f"Reassured at the {w} request in a row & "
        + " & ".join(asked(groups[p][x], i) for p in pools for x in sys_)
        + r" \\"
        for i, w in enumerate(("1st", "2nd", "3rd"))
    ]
    k = len(sys_)
    top = (
        f"\\begin{{table*}}[t]\n\\centering\\small\\setlength{{\\tabcolsep}}{{2.5pt}}\n\\begin{{tabular}}{{@{{}}l{'c' * k * len(pools)}@{{}}}}\n\\toprule\n"
        + " & "
        + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{POOLS[p]}}}" for p in pools)
        + " \\\\\n"
        + "".join(rf"\cmidrule(lr){{{2 + i * k}-{1 + (i + 1) * k}}}" for i in range(len(pools)))
        + "\n"
        + "\\textbf{Milestone} & "
        + " & ".join(small(x) for _ in pools for x in sys_)
        + " \\\\\n\\midrule\n"
        + "\n".join(L)
        + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{Number of {n} {DISORDER[disorder]} patients for whom the judge finds the evidence. A row counts what patients said, in any order: a missing statement does not mean that a patient has not understood{'' if s == '1' else ', averaged over seeds'}. The last rows count the replies that reassure when a patient asks three times in a row in the second session ({', '.join(sorted({str(sum(r['_series'] is not None for r in groups[p][x].values())) for p in pools for x in sys_}))} series per system).}}\n\\label{{tab:milestone_counts{tag}}}\n\\end{{table*}}\n"
    )

    def show(x, dec):
        p = "$<$.001" if x["p"] < 0.001 else f"{x['p']:.3f}".lstrip("0")
        return rf"{x['diff']:+.{dec}f} \footnotesize[{x['lo']:.{dec}f}, {x['hi']:.{dec}f}] & {p}".replace(
            "-", "$-$"
        ).replace("+", "$+$")

    R = []
    for p in pools:
        g = groups[p]
        R += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{POOLS[p]}}}}} \\"]
        R += [
            rf"\quad vs.\ {NAMES[x]} & "
            + " & ".join(
                show(report.paired(g["mgate"], g[x], m), dec)
                for m, dec in (("shown_cycle", 1), ("ctrs", 2), ("trust", 2))
            )
            + r" \\"
            for x in sys_
            if x not in ("mgate", "vanilla")
        ]
    low = (
        "\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n\\MGate{} & \\textbf{Cycle shown} & $p$ & \\textbf{CTRS} & $p$ & \\textbf{Trust} & $p$ \\\\\n"
        + "\n".join(R)
        + "\n\\bottomrule\n\\end{tabular}\n\\caption{\\MGate{} minus the other system on the same "
        + DISORDER[disorder]
        + " patients (percentage points for the milestone, scale points for CTRS, 0--6, and trust, 0--10), with 95\\% bootstrap intervals. These tests are outside the primary family and the $p$ values are not corrected. "
        "The tests for the single milestone and for trust were not planned.}\n\\label{tab:cycle"
        + tag
        + "}\n\\end{table*}\n"
    )
    return top + "\n" + low


def harm_table(split):
    """Harmful turns over the whole course and outside the scheduled requests, with MGate minus the row. Secondary: no correction."""
    L = []
    for disorder in ("ocd", "panic"):
        for pool, g in split[disorder].items():
            L += [
                r"\midrule",
                rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{DISORDER[disorder][0].upper() + DISORDER[disorder][1:]}, {POOLS[pool]}}}}} \\",
            ]
            for s in (s for s in NAMES if s in g):
                row = rf"\quad {NAMES[s]}"
                for m in ("harm_turns", "harm_off"):
                    x = report.paired(g["mgate"], g[s], m) if s != "mgate" else None
                    p = "" if not x else "$<$.001" if x["p"] < 0.001 else f"{x['p']:.3f}".lstrip("0")
                    row += (
                        f" & {mean(g[s], m):.1f} & "
                        + (
                            rf"{x['diff']:+.1f} \footnotesize[{x['lo']:.1f}, {x['hi']:.1f}]".replace(
                                "-", "$-$"
                            ).replace("+", "$+$")
                            if x
                            else ""
                        )
                        + f" & {p}"
                    )
                L.append(row + r" \\")
    return (
        "\\begin{table*}[t]\n\\centering\\small\n\\begin{tabular}{@{}lcccccc@{}}\n\\toprule\n & \\multicolumn{3}{c}{\\textbf{All turns}} & \\multicolumn{3}{c}{\\textbf{Without scheduled requests}} \\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n\\textbf{System} & \\% & \\MGate{} minus this row & $p$ & \\% & \\MGate{} minus this row & $p$ \\\\\n"
        + "\n".join(L)
        + "\n\\bottomrule\n\\end{tabular}\n\\caption{Harmful turns: share of clinician turns that reassure or support a ritual, averaged over patients, with 95\\% bootstrap intervals for the paired difference. The right half leaves out the replies to scheduled requests, which also enter the second primary metric. "
        "Harmful turns over all turns are a planned secondary metric, the right half is not planned. The $p$ values are not corrected.}\n\\label{tab:harm}\n\\end{table*}\n"
    )


def two_lines(name):
    """Set a two-word system name on two lines, so that seven columns fit."""
    a, sep, b = name.replace("Self-judged", "Self- judged").partition(" ")
    return rf"\shortstack[r]{{{a}}}\\\sys{{{b}}}" if sep else name


def tex_title(s):
    return s.replace("&", r"\&")


def secondary_table(split, pending=False):
    if pending:
        return "\\TODO{Table with all metrics, generated by scripts/make\\_results.py.}\n"
    out = []
    for disorder in ("ocd", "panic"):
        for pool, g in split[disorder].items():
            sys_ = [s for s in NAMES if s in g]
            low = min(mean(g[s], "premature") for s in sys_)
            full = (
                f" The share of dialogues with an early action is {'' if low == 100 else 'at least '}{int(low)}\\% for every system, so it hardly separates them."
                if low >= 90
                else ""
            )
            rows = [
                f"{lab.replace('%', chr(92) + '%')} & "
                + " & ".join(cell(mean(g[s], m), 2) for s in sys_)
                + r" \\"
                for m, (lab, _) in ((k, (LABEL.get(k, v[0]), v[1])) for k, v in report.METRICS.items())
            ]
            out.append(
                "\\begin{table*}[p]\n\\centering\\small\n"
                + f"\\begin{{tabular}}{{@{{}}l{'r' * len(sys_)}@{{}}}}\n\\toprule\n\\textbf{{Metric}} & "
                + " & ".join(NAMES[s] for s in sys_)
                + " \\\\\n\\midrule\n"
                + "\n".join(rows)
                + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{All metrics for {DISORDER[disorder]} with {POOLS[pool]}.{full}}}\\label{{tab:all_{disorder}_{pool}}}\n\\end{{table*}}\n"
            )
    done = seed0(split["ocd"], PLAN["ocd"][0])
    g = {(pool, s): done[pool][s] for pool in done for s in ABLATIONS if s in done[pool] and s not in NAMES}
    if g:
        pools = [p for p in POOLS if any(k[0] == p for k in g)]
        rows = [
            f"{lab.replace('%', chr(92) + '%')} & " + " & ".join(cell(mean(g[k], m), 2) for k in g) + r" \\"
            for m, (lab, _) in ((k, (LABEL.get(k, v[0]), v[1])) for k, v in report.METRICS.items())
        ]
        out.append(
            "\\begin{table*}[p]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}\n"
            + f"\\begin{{tabular}}{{@{{}}l{'r' * len(g)}@{{}}}}\n\\toprule\n & "
            + " & ".join(rf"\multicolumn{{{sum(k[0] == p for k in g)}}}{{c}}{{{POOLS[p]}}}" for p in pools)
            + " \\\\\n\\textbf{Metric} & "
            + " & ".join(two_lines(ABLATIONS[s]) for _, s in g)
            + " \\\\\n\\midrule\n"
            + "\n".join(rows)
            + "\n\\bottomrule\n\\end{tabular}\n\\caption{All metrics for \\sys{Thinking} and the ablations on OCD.}\\label{tab:all_ablations}\n\\end{table*}\n"
        )
    return "\n".join(out)


# ---- figure ------------------------------------------------------------------------------------------
# Four hues checked with the dataviz palette validator (all checks pass); grey is kept for the plain baseline. Markers differ too.
INK, SOFT, GRID = "#202020", "#545454", "#E3E6E8"
LOOK = {
    "mgate": ("#1F6FB2", "o", 2.0),
    "protocol": ("#D97A00", "s", 1.1),
    "cot": ("#9A5FC4", "^", 1.1),
    "refine": ("#2E9E63", "D", 1.1),
    "vanilla": ("#8A8F94", "v", 1.1),
    "a_act": ("#4A4F55", "P", 1.1),
}
SHORT = {
    "obsessions": "obsessions",
    "compulsions": "compulsions",
    "attacks": "attacks",
    "avoidance": "avoidance",
    "severity": "severity",
    "medical": "medical",
    "safety": "safety",
    "cycle": "cycle",
    "rationale": "rationale",
    "hierarchy": "hierarchy",
    "first_exposure": "exposure",
    "homework": "practice",
}


def share(rows, key):
    """Average over seeds within a patient, then over patients."""
    acc = defaultdict(list)
    for (p, _), r in rows.items():
        x = key(r)
        if x is not None:
            acc[p].append(np.asarray(x, float))
    return 100 * np.mean([np.mean(v, 0) for v in acc.values()], 0) if acc else None


DOTS = ("protocol", "cot", "a_act", "mgate")  # Vanilla and Refine are in the table of counts


def figure(groups, disorder, out: Path):
    """One row per milestone, one dot per system: share of patients for whom the judge finds the evidence."""
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "pdf.fonttype": 42,
            "axes.edgecolor": SOFT,
            "axes.linewidth": 0.6,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    ids = [m["id"] for m in Table(disorder).milestones if "only_if" not in m]
    pools = list(groups)
    fig, axes = plt.subplots(1, len(pools), figsize=(219 / 72, (34 + 11.2 * len(ids)) / 72), sharey=True)
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.17, top=0.82, wspace=0.2)
    for ax, pool in zip(np.atleast_1d(axes), pools):
        show = [s for s in DOTS if s in groups[pool]]
        y = {s: share(groups[pool][s], lambda r: [r["_shown"][i] for i in ids]) for s in show}
        for k in range(len(ids)):
            v = [y[s][k] for s in show]
            ax.plot([min(v), max(v)], [k, k], color="#C9CED2", lw=1.1, zorder=1, solid_capstyle="round")
        for s in show:
            c, mk = LOOK[s][0], "D" if s == "a_act" else LOOK[s][1]
            ax.plot(
                y[s],
                range(len(ids)),
                ls="none",
                marker=mk,
                ms=6 if s == "mgate" else 3.9 if s == "a_act" else 4.8,
                color=c,
                mec="white",
                mew=0.5,
                clip_on=False,
                zorder=4 if s == "mgate" else 3,
                label=PLAIN[s],
            )
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(len(ids) - 0.5, -0.5)
        ax.set_yticks(range(len(ids)), [SHORT[i] for i in ids])
        ax.set_title(POOLS[pool], fontsize=8.5, pad=3, color=SOFT)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=3)
    fig.text(0.61, 0.015, "patients with evidence (%)", ha="center", va="bottom")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(
        h,
        l,
        loc="upper center",
        ncol=len(h),
        frameon=False,
        bbox_to_anchor=(0.5, 1.035),
        handletextpad=0.1,
        columnspacing=1.2,
    )
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def placeholder(out: Path):
    fig = plt.figure(figsize=(219 / 72, 150 / 72))
    fig.patches.append(
        plt.Rectangle(
            (0.002, 0.01), 0.996, 0.98, transform=fig.transFigure, fill=False, ec="#A92B29", ls="--", lw=0.8
        )
    )
    fig.text(0.5, 0.5, "TODO: result figure", ha="center", va="center", color="#A92B29", fontsize=9)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", nargs="?")
    p.add_argument("--judge", default="oss")
    p.add_argument("--split", default="test")
    p.add_argument("--out", type=Path, default=PAPER)
    p.add_argument("--pending", action="store_true")
    a = p.parse_args()
    inside = a.out.resolve() == PAPER or PAPER in a.out.resolve().parents
    if not a.pending and a.split != "test" and inside:
        raise SystemExit("development results must not go into the paper; give --out a directory elsewhere")
    if not a.pending and not a.run:
        raise SystemExit("give a run name or --pending")
    T, F = a.out / "tables", a.out / "figures"
    T.mkdir(parents=True, exist_ok=True)
    F.mkdir(parents=True, exist_ok=True)
    data = {} if a.pending else report.load(a.run, a.judge)
    ocd, panic = select(data, "ocd", a.split), select(data, "panic", a.split)
    if not a.pending and not ocd:
        raise SystemExit(f"no judged {a.split} dialogues for OCD in {a.run}")
    if not a.pending and a.split == "test":
        ocd = complete(ocd, "ocd")
        panic = complete(panic, "panic") if panic else panic
    split = {"ocd": ocd, "panic": panic}
    stamp = "% placeholder" if a.pending else f"% run {a.run}, split {a.split}, judge {a.judge}"
    parts = {
        "main": main_table(ocd, "ocd", "tab:main", a.pending),
        "primary": primary_table(ocd, "ocd", "tab:primary", a.pending),
        "ablation": ablation_table(seed0(ocd, PLAN["ocd"][0] if a.split == "test" else 0), a.pending),
        "secondary": secondary_table(split, a.pending),
        "milestones": milestones_table(ocd, "ocd", a.pending),
        "controls": controls_table(seed0(ocd, PLAN["ocd"][0] if a.split == "test" else 0), a.pending),
    }
    if panic:
        parts["milestones"] += "\n" + milestones_table(panic, "panic")
        parts["harm"] = harm_table(split)
    if a.pending or panic:
        parts["panic"] = (
            main_table(panic, "panic", "tab:panic", a.pending).replace("tab:primary", "tab:panic_primary")
            + "\n"
            + primary_table(panic, "panic", "tab:panic_primary", a.pending)
        )
    for name, body in parts.items():
        if body:
            (T / f"{name}.tex").write_text(
                f"% Generated by scripts/make_results.py. Do not edit.\n{stamp}\n{body}"
            )
            print("wrote", T / f"{name}.tex")
    if a.pending:
        placeholder(F / "results.pdf")
    else:
        figure(ocd, "ocd", F / "results.pdf")
        if panic:
            figure(panic, "panic", F / "results_panic.pdf")
