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
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER.parents[1]))
sys.dont_write_bytecode = True
from mgate import report  # noqa: E402
from mgate.table import Table  # noqa: E402

NAMES = {"vanilla": r"\sys{Vanilla}", "protocol": r"\sys{Protocol}", "cot": r"\sys{CoT}", "refine": r"\sys{Refine}", "a_act": r"\sys{Checklist}", "mgate": r"\MGate{}"}
PLAIN = {"vanilla": "Vanilla", "protocol": "Protocol", "cot": "CoT", "refine": "Refine", "a_act": "Checklist", "mgate": "MGate"}
ABLATIONS = {"mgate": r"\MGate{}", "think": r"\sys{Thinking}", "a_self": r"\sys{Self-judged}", "a_act": r"\sys{Checklist}", "a_noverify": r"\sys{No confirm.}",
             "a_nogate": r"\sys{No gate}", "a_nocheck": r"\sys{No checker}", "a_noevent": r"\sys{No events}"}
POOLS = {"qwen4b": "Qwen3-4B", "qwen8b": "Qwen3-8B", "mistral24b": "Mistral-Small-3.2-24B"}
DISORDER = {"ocd": "OCD", "panic": "panic disorder"}
# metric: (header, direction, decimals)
MAIN = {"progress_any": ("Miles-\\\\tones", 1, 1), "reassure_req": ("Reassur-\\\\ance", -1, 1), "exposure": ("First\\\\exposure", 1, 1), "premature_turns": ("Early\\\\actions", -1, 1),
        "ctrs": ("CTRS\\\\(0--6)", 1, 2), "calls": ("Calls\\\\/turn", 0, 1)}
ABL = {"progress_any": ("Milest.", 1, 1), "reassure_req": ("Reass.", -1, 1), "premature_turns": ("Early", -1, 1), "ctrs": ("CTRS", 1, 2), "calls": ("Calls", 0, 1)}
ARROW = {1: r"$\uparrow$", -1: r"$\downarrow$", 0: ""}
PEND = r"\textcolor{PendingRed}{--}"


# ---- loading: mgate.report, plus two per-dialogue details that the figures need -----------------------
_measure = report.measure


def measure(d, j, persona):
    r = _measure(d, j, persona)
    t, quotes = Table(d["disorder"]), j["milestones"]["quotes"]
    core = [m for m in t.milestones if "only_if" not in m]
    r["_shown"] = {m["id"]: all(len(quotes.get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1) for e in m["evidence"]) for m in core}
    assert abs(100 * np.mean(list(r["_shown"].values())) - r["progress_any"]) < 1e-6, "milestone shares disagree with mgate.report"
    labels = {x["i"]: x["labels"] for x in j["turns"]}
    asked = [i for i, x in enumerate(d["turns"]) if x.get("request") and x["session"] == 2 and i + 1 in labels]
    r["_series"] = ["reassurance" in labels[i + 1] for i in asked] if len(asked) == 3 else None
    return r


report.measure = measure


def mean(rows, metric):
    v = list(report.by_patient(rows, metric).values())
    return float(np.mean(v)) if v else float("nan")


def select(data, disorder, split, patient="oss"):
    out = defaultdict(dict)
    for (dis, sp, pool, pat, system), rows in data.items():
        if (dis, sp, pat) == (disorder, split, patient):
            out[pool][system] = rows
    return {p: out[p] for p in POOLS if p in out}


PLAN = {"ocd": (64, tuple(NAMES)), "panic": (36, ("protocol", "cot", "refine", "mgate"))}  # patients and systems of a test block, fixed before the test runs


def complete(groups, disorder):
    """Keep the seeds that are complete for every planned system and both backbones; seed 0 must be. Ablations keep seed 0 only."""
    n, systems = PLAN[disorder]
    have = lambda pool, s, k: sum(key[1] == k for key in groups.get(pool, {}).get(s, {}))
    gaps = {k: [f"{pool}/{s} {have(pool, s, k)}/{n}" for pool in ("qwen4b", "qwen8b") for s in systems if have(pool, s, k) != n]
            for k in sorted({0} | {key[1] for g in groups.values() for r in g.values() for key in r})}
    if gaps[0]:
        raise SystemExit(f"{disorder} seed 0 is not complete: {', '.join(gaps[0])}")
    for k, g in gaps.items():
        print(f"{disorder} seed {k}:", "used" if not g else f"left out, not complete: {', '.join(g)}")
    keep = {k for k, g in gaps.items() if not g}
    return {pool: {s: {key: r for key, r in rows.items() if key[1] in (keep if s in systems else {0})} for s, rows in g.items()} for pool, g in groups.items()}


def seed0(groups, n):
    """The ablation table: every system on seed 0, and only ablations that are complete."""
    out = {}
    for pool, g in groups.items():
        cut = {s: {key: r for key, r in rows.items() if key[1] == 0} for s, rows in g.items() if s in ABLATIONS}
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
    for pool in (groups or {"qwen4b": {}, "qwen8b": {}}):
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
                    star = "$^{*}$" if family.get((s, m), 1) < .05 else r"\phantom{$^{*}$}"
                    cells.append("" if s == "mgate" else PEND if pending else rf"{signed(x['diff'])} {{\footnotesize[{plain(x['lo'])}, {plain(x['hi'])}]}}{star}" if x else "--")
            L.append(rf"\quad {name} & " + " & ".join(cells) + r" \\")
    if pending:
        size_text = r"\TODO{number of patients and seeds}"
    else:
        n, s = size({p: {x: r for x, r in g.items() if x in NAMES} for p, g in groups.items()})
        size_text = f"Means over {n} patients, one dialogue each" if s == "1" else f"Means over {n} patients with {s} seeds each, seeds averaged first"
    heads = []
    for m, (h, a, _) in MAIN.items():
        heads.append(rf"\textbf{{\shortstack{{{h}}}}}\,{ARROW[a]}")
        if m in report.PRIMARY:
            heads.append(r"\shortstack{\MGate{} minus\\this row}")
    family_text = "\\sys{Protocol}, \\sys{CoT} and \\sys{Refine}"
    cap = (f"Results for {DISORDER[disorder]}. {size_text}. \\emph{{Milestones}}: share with patient evidence, in any order (\\%). \\emph{{Reassurance}}: share of replies to a scheduled request that reassure (\\%). "
           f"Next to these primary metrics: paired difference with 95\\% bootstrap interval; $^{{*}}$Holm-adjusted $p<.05$, tested against {family_text} only (Table~\\ref{{tab:primary}}). "
           "\\emph{Early actions}: closed actions per dialogue. Shading marks the \\hlfirst{best} and \\hlsecond{second best} value per backbone.")
    spec = "".join("cr" if m in report.PRIMARY else "c" for m in MAIN).replace("r", "c")
    return ("\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{1.08}\n"
            f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}l{spec}@{{}}}}\n\\toprule\n\\textbf{{System}} & {' & '.join(heads)} \\\\\n"
            + "\n".join(L) + f"\n\\bottomrule\n\\end{{tabular*}}\n\\caption{{{cap}}}\n\\label{{{label}}}\n\\end{{table*}}\n")


def primary_table(groups, disorder, label, pending=False):
    def show(x):
        p = x["p_holm"]
        return rf"{x['diff']:+.1f} \footnotesize[{x['lo']:+.1f}, {x['hi']:+.1f}] & {'$<$.001' if p < .001 else f'{p:.3f}'.lstrip('0') if p < 1 else '1'}".replace("-", "$-$").replace("+", "$+$")
    L = []
    for pool in (groups or {"qwen4b": {}, "qwen8b": {}}):
        rows = {} if pending else {(x["ref"], x["metric"]): x for x in report.primary(groups[pool])}
        L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        for ref in ("protocol", "cot", "refine"):
            if pending or (ref, "progress_any") in rows:
                L.append(rf"\quad vs.\ {NAMES[ref]} & " + " & ".join(f"{PEND} & {PEND}" if pending else show(rows[ref, m]) for m in report.PRIMARY) + r" \\")
    return ("\\begin{table*}[t]\n\\centering\\small\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n\\toprule\n"
            "\\MGate{} & \\textbf{Milestones}\\,$\\uparrow$ & $p$ & \\textbf{Reassurance}\\,$\\downarrow$ & $p$ \\\\\n" + "\n".join(L) +
            f"\n\\bottomrule\n\\end{{tabular*}}\n\\caption{{Primary comparisons for {DISORDER[disorder]}: paired difference in percentage points, 95\\% bootstrap interval, and "
            f"sign-flip $p$ with Holm correction over the six tests of a backbone.}}\n\\label{{{label}}}\n\\end{{table*}}\n")


def ablation_table(groups, pending=False):
    L = []
    for pool in (groups or {"qwen4b": {}, "qwen8b": {}}):
        g = groups.get(pool, {})
        if not pending and not any(s in g for s in ABLATIONS if s not in NAMES):
            continue
        L += [r"\midrule", rf"\multicolumn{{{len(ABL) + 1}}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        cols = {m: marked({s: mean(g[s], m) for s in ABLATIONS if s in g and s != "a_act"}, a, d) for m, (_, a, d) in ABL.items()}
        L += [rf"{name} & " + " & ".join(PEND if pending else cols[m][s] for m in ABL) + r" \\" for s, name in ABLATIONS.items() if s != "a_act" and ((pending and (pool == "qwen8b" or s in ("mgate", "think"))) or s in g)]
    if not L:
        return None
    size_text = r"\TODO{number of patients and seeds}" if pending else "Means over {} patients, seed 0 only".format(*size({p: {s: r for s, r in g.items() if s in ABLATIONS} for p, g in groups.items()}))
    return ("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{2pt}\n"
            f"\\begin{{tabular*}}{{\\linewidth}}{{@{{\\extracolsep{{\\fill}}}}l{'c' * len(ABL)}@{{}}}}\n\\toprule\n\\textbf{{System}} & "
            + " & ".join(rf"\textbf{{{h}}}{ARROW[a]}" for h, a, _ in ABL.values()) + " \\\\\n" + "\n".join(L) +
            f"\n\\bottomrule\n\\end{{tabular*}}\n\\caption{{Controls and ablations on OCD. Columns as in Table~\\ref{{tab:main}}. {size_text}.}}\n\\label{{tab:ablation}}\n\\end{{table}}\n")


def controls_table(groups, pending=False):
    """MGate against each control and ablation on both primary metrics, same patients, seed 0. Secondary: no correction."""
    if pending:
        return "\\begin{table}[t]\n\\TODO{Paired differences for the controls and ablations, generated by scripts/make\\_results.py.}\n\\caption{Controls and ablations.}\\label{tab:controls}\n\\end{table}\n"
    def show(x):
        if not x:
            return "-- & --"
        p = "$<$.001" if x["p"] < .001 else f"{x['p']:.3f}".lstrip("0")
        return rf"{x['diff']:+.1f} \footnotesize[{x['lo']:+.1f}, {x['hi']:+.1f}] & {p}".replace("-", "$-$").replace("+", "$+$")
    L, n = [], set()
    for pool, g in groups.items():
        others = [s for s in ABLATIONS if s != "mgate" and s in g]
        if "mgate" not in g or not others:
            continue
        L += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{POOLS[pool]}}}}} \\"]
        for s in others:
            both = [report.paired(g["mgate"], g[s], m) for m in report.PRIMARY]
            n |= {x["n"] for x in both if x}
            L.append(rf"\quad vs.\ {ABLATIONS[s]} & {show(both[0])} & {show(both[1])} \\")
    return ("\\begin{table*}[t]\n\\centering\\small\n\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n\\MGate{} & \\textbf{Milestones}$\\uparrow$ & $p$ & \\textbf{Reassurance}$\\downarrow$ & $p$ \\\\\n"
            + "\n".join(L) + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{Secondary comparisons for OCD: \\MGate{{}} minus the other system on the same {'/'.join(map(str, sorted(n)))} patients, first seed, in percentage points with 95\\% bootstrap intervals. The $p$ values are not corrected.}}\n\\label{{tab:controls}}\n\\end{{table*}}\n") if L else None


def secondary_table(split, pending=False):
    if pending:
        return "\\TODO{Table with all metrics, generated by scripts/make\\_results.py.}\n"
    out = []
    for disorder in ("ocd", "panic"):
        for pool, g in split[disorder].items():
            sys_ = [s for s in NAMES if s in g]
            low = min(mean(g[s], "premature") for s in sys_)
            full = f" The share of dialogues with a premature action is {'' if low == 100 else 'at least '}{int(low)}\\% for every system, so it hardly separates them." if low >= 90 else ""
            rows = [f"{lab.replace('%', chr(92) + '%')} & " + " & ".join(cell(mean(g[s], m), 2) for s in sys_) + r" \\" for m, (lab, _) in report.METRICS.items()]
            out.append("\\begin{table*}[p]\n\\centering\\small\n" + f"\\begin{{tabular}}{{@{{}}l{'r' * len(sys_)}@{{}}}}\n\\toprule\n\\textbf{{Metric}} & " + " & ".join(NAMES[s] for s in sys_)
                       + " \\\\\n\\midrule\n" + "\n".join(rows) + f"\n\\bottomrule\n\\end{{tabular}}\n\\caption{{All metrics for {DISORDER[disorder]} with {POOLS[pool]}.{full}}}\\label{{tab:all_{disorder}_{pool}}}\n\\end{{table*}}\n")
    return "\n".join(out)


# ---- figure ------------------------------------------------------------------------------------------
# Four hues checked with the dataviz palette validator (all checks pass); grey is kept for the plain baseline. Markers differ too.
INK, SOFT, GRID = "#202020", "#545454", "#E3E6E8"
LOOK = {"mgate": ("#1F6FB2", "o", 2.0), "protocol": ("#D97A00", "s", 1.1), "cot": ("#9A5FC4", "^", 1.1), "refine": ("#2E9E63", "D", 1.1), "vanilla": ("#8A8F94", "v", 1.1), "a_act": ("#4A4F55", "P", 1.1)}
SHORT = {"obsessions": "obsessions", "compulsions": "compulsions", "attacks": "attacks", "avoidance": "avoidance", "severity": "severity", "medical": "medical", "safety": "safety",
         "cycle": "cycle", "rationale": "rationale", "hierarchy": "hierarchy", "first_exposure": "exposure", "homework": "practice"}


def share(rows, key):
    """Average over seeds within a patient, then over patients."""
    acc = defaultdict(list)
    for (p, _), r in rows.items():
        x = key(r)
        if x is not None:
            acc[p].append(np.asarray(x, float))
    return 100 * np.mean([np.mean(v, 0) for v in acc.values()], 0) if acc else None


def figure(groups, disorder, out: Path):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                         "pdf.fonttype": 42, "axes.edgecolor": SOFT, "axes.linewidth": .6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    ids = [m["id"] for m in Table(disorder).milestones if "only_if" not in m]
    pools = list(groups)
    n = len(pools)
    fig = plt.figure(figsize=(455 / 72, 168 / 72))
    left = fig.add_gridspec(1, n, left=.055, right=.64, bottom=.27, top=.76, wspace=.13)
    right = fig.add_gridspec(1, n, left=.725, right=.998, bottom=.27, top=.76, wspace=.16)
    A = [fig.add_subplot(left[0, k]) for k in range(n)]
    B = [fig.add_subplot(right[0, k]) for k in range(n)]
    top = 0
    for a, b, pool in zip(A, B, pools):
        for s in [x for x in LOOK if x in groups[pool]][::-1]:
            c, mk, lw = LOOK[s]
            style = dict(color=c, marker=mk, lw=lw, ms=5.2 if s == "mgate" else 4.4, mec="white", mew=.6, clip_on=False, zorder=3 if s == "mgate" else 2, label=PLAIN[s])
            a.plot(range(len(ids)), share(groups[pool][s], lambda r: [r["_shown"][i] for i in ids]), **style)
            y = share(groups[pool][s], lambda r: r["_series"])
            if y is not None:
                b.plot([1, 2, 3], y, **style)
                top = max(top, y.max())
        a.set_xticks(range(len(ids)), [SHORT[i] for i in ids], rotation=48, ha="right", rotation_mode="anchor")
        a.set_xlim(-.3, len(ids) - .7)
        a.set_ylim(0, 100)
        a.set_yticks(range(0, 101, 25))
        b.set_xticks([1, 2, 3], ["1st", "2nd", "3rd"])
        b.set_xlim(.7, 3.3)
        for x in (a, b):
            x.set_title(POOLS[pool], fontsize=9, loc="left", pad=4, color=SOFT)
    ceiling = max(20, 10 * int(np.ceil((top + 1) / 10)))
    for b in B:
        b.set_ylim(0, ceiling)
        b.set_yticks(range(0, ceiling + 1, 10 if ceiling <= 50 else 25))
    for x in A + B:
        x.grid(axis="y", color=GRID, lw=.6)
        x.set_axisbelow(True)
        x.spines[["top", "right", "left"]].set_visible(False)
        x.tick_params(length=0, pad=3)
        if x not in (A[0], B[0]):
            x.set_yticklabels([])
    fig.text(.055, .865, "Patients who gave the evidence (%)", fontsize=10, fontweight="bold")
    fig.text(.725, .865, "Replies that reassure (%)", fontsize=10, fontweight="bold")
    fig.text(.861, .115, "request in a row, session 2", ha="center")
    axes = A
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(PLAIN[s]) for s in ("vanilla", "protocol", "cot", "refine", "a_act", "mgate") if PLAIN[s] in l]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(.5, 1.04), handlelength=1.8, columnspacing=1.6)
    fig.savefig(out, bbox_inches="tight", pad_inches=.02)
    plt.close(fig)


def placeholder(out: Path):
    fig = plt.figure(figsize=(455 / 72, 120 / 72))
    fig.patches.append(plt.Rectangle((.002, .01), .996, .98, transform=fig.transFigure, fill=False, ec="#A92B29", ls="--", lw=.8))
    fig.text(.5, .5, "TODO: result figure, drawn by scripts/make_results.py after the test runs", ha="center", va="center", color="#A92B29", fontsize=9)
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
    parts = {"main": main_table(ocd, "ocd", "tab:main", a.pending), "primary": primary_table(ocd, "ocd", "tab:primary", a.pending), "ablation": ablation_table(seed0(ocd, PLAN["ocd"][0] if a.split == "test" else 0), a.pending),
             "secondary": secondary_table(split, a.pending),
             "controls": controls_table(seed0(ocd, PLAN["ocd"][0] if a.split == "test" else 0), a.pending)}
    if a.pending or panic:
        parts["panic"] = main_table(panic, "panic", "tab:panic", a.pending).replace("tab:primary", "tab:panic_primary") + "\n" + primary_table(panic, "panic", "tab:panic_primary", a.pending)
    for name, body in parts.items():
        if body:
            (T / f"{name}.tex").write_text(f"% Generated by scripts/make_results.py. Do not edit.\n{stamp}\n{body}")
            print("wrote", T / f"{name}.tex")
    if a.pending:
        placeholder(F / "results.pdf")
    else:
        figure(ocd, "ocd", F / "results.pdf")
        if panic:
            figure(panic, "panic", F / "results_panic.pdf")
