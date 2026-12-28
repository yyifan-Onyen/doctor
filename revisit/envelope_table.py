"""Render the conditional gap and complete-interview audit from locked reports."""
import argparse
from pathlib import Path

import numpy as np

from . import cascade_board as board
from .cascade_envelope import PAPER, REFERENCE, ROOT, TERMINAL, bounded, checksum, close, identity
from .cascade_envelope import load, monitor, prior, seal, terminal

EPS = 1e-12


def equal(x, y):
    assert abs(x-y) < EPS, (x, y)


def read(b, part, expanded, stamp, old):
    location = ROOT/part/f"{b}.json"
    d = seal.read(location)
    assert (d["part"], d["b"], d["plan"], d["alpha"]) == (part, b, stamp, board.ALPHA)
    table, keys = monitor(b, part, expanded)
    assert keys == [x["source"] for x in load(part)[::4]] and len(keys) == len(set(keys)) == d["n"]
    assert checksum(keys) == d["source"] and set(table) == set(d["board"])
    assert len(table) == d["readers"]
    if part == "test":
        assert expanded and len(table) == 275 and set(table) == set(board.names())
    close_result = terminal(b, part)
    assert checksum(close_result) == checksum(d["closing"]) and set(close_result) == set(close.CLOSERS)
    target = np.asarray(close_result[TERMINAL]["values"]["six"])
    first = table[REFERENCE]
    assert (target <= first).all()
    equal(d["first"], first.mean())
    equal(d["six"], target.mean())
    scores = d["board"]
    for code, y in table.items():
        r = scores[code]
        dif = y-target
        assert r["diff"] == checksum(dif.tolist())
        equal(r["score"], y.mean())
        equal(r["gap"], y.mean()-d["six"])
        equal(r["upper"], bounded.upper(dif, d["alpha"]))
        assert r["more"] == (dif > EPS).sum() and r["less"] == (dif < -EPS).sum()
    equal(d["highest"], max(x["score"] for x in scores.values()))
    equal(d["upper"], max(x["upper"] for x in scores.values()))
    equal(d["gap"], d["highest"]-d["six"])
    equal(d["ceiling"], bounded.upper(1-target, d["alpha"]))
    assert d["upper"] <= d["ceiling"] + EPS
    assert d["rank"] == 1 + sum(x["score"] > d["first"]+EPS for x in scores.values())
    assert d["winner"] == sorted(k for k, v in scores.items() if v["score"] > d["highest"]-EPS)
    assert d["driver"] == sorted(k for k, v in scores.items() if v["upper"] > d["upper"]-EPS)
    for k, r in d["paired"].items():
        assert r["n"] == len(keys)
        equal(r["delta"], d["six"]-scores[k]["score"])
    previous = {}
    inputs = [identity(str(location))]
    for section in (["methods", "sensitivity"] if expanded else ["methods"]):
        path = prior.ROOT/part/f"{section}-{b}.json"
        p = seal.read(path)
        inputs.append(identity(str(path)))
        assert p["plan"] == checksum(old) and p["source_key"] == checksum(keys)
        assert p["candidates"] == len(p["results"]) and set(p["results"]) <= set(old[section])
        if part == "test":
            assert set(p["results"]) == set(old[section])
        subset = {k: table[k] for k in p["results"]}
        for k, vals in subset.items():
            assert p["results"][k]["source_checksum"] == checksum(vals.tolist())
            equal(p["results"][k]["estimate"], scores[k]["score"])
        check = prior.interval(subset)
        for k in ("upper", "gap"):
            equal(p[k], check[k])
        previous[section] = p
    return dict(records=inputs, new=d, old=previous)


def output(part, data, extended):
    title = "Test" if part == "test" else "Development"
    text = [
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrrrr@{}}\toprule",
        r"Size & Choice & Target & Entries & Distinct & Higher & First & Score & Best & Gap & Limit\\\midrule",
    ]
    for b, item in data.items():
        d = item["new"]
        for s, p in item["old"].items():
            a = p["results"]
            y = a[prior.REFERENCE]["estimate"]
            more = sum(v["estimate"] > y+EPS for v in a.values())
            distinct = len(set(v["source_checksum"] for v in a.values()))
            row = [f"{b}B" if s == "methods" else "", "Fixed", "Four",
                   str(len(a)), str(distinct), str(more)] + [f"{100*x:.2f}" for x in
                      (y, y, y+p["gap"], p["gap"], p["upper"])]
            text.append(" & ".join(row) + r"\\")
        distinct = len(set(x["diff"] for x in d["board"].values()))
        row = ["", "All orders", "Complete", str(d["readers"]), str(distinct), str(d["rank"]-1)]
        row += [f"{max(0,100*d[key]):.2f}" for key in ("first","six","highest","gap","upper")]
        text.append(" & ".join(row) + r"\\")
        text.append(r"\addlinespace[3pt]")
    text[-1] = r"\bottomrule\end{tabular*}"
    text += [r"\caption{" + title +
             " comparison with two readers chosen on development data. Distinct counts different vectors of "
             "source scores. Higher counts entries beating the chosen reader's first decisions (First). "
             "Score gives its target outcome. Best gives the highest first-decision score in the row. "
             "The last two columns show Best minus Score and a one-sided upper limit in points. "
             + ("Development values illustrate the calculation only. " if part=="dev" else "")
             + "Some entries are ablations with different costs.}",
             r"\label{tab:envelope}\end{table*}"]
    for b, item in data.items():
        d = item["new"]
        c = d["closing"]
        print(part, b, "table", text[4 if b == 4 else -5], flush=True)
        print("first,complete,best,limit,ceiling", *(round(100*d[k],3) for k in
              ("first", "six", "highest", "upper", "ceiling")), flush=True)
        print("closing", {k:round(100*v["averages"]["six"],3) for k,v in c.items()})
    text += [r"\paragraph{A full interview against perfect summaries.}",
             "We fixed a second policy after development. It uses all orders with the 45 checks "
             "of Appendix~\\ref{sec:order} and averages the two readings of the last reply "
             "(Appendix~\\ref{sec:closing}). We require success on all four inputs, including all six "
             "possible replies to each required question. Even a perfect summarizer cannot turn a source "
             "with an incorrect first decision into a success. We therefore compare our complete score with "
             "each rival's first decisions, including our own, using the same maximum of upper limits "
             "(Table~\\ref{tab:envelope})."]
    text += ["The largest comparison adds 40 single-bit variants, 32 weakly supervised readers, "
             "six alternatives for representing text spans, 18 ways to recover the label meanings and "
             "eight choices of checks." + ("" if extended else " The two coverage controls and 32 example "
                                                     "variants are pending in this development comparison.")]
    text += [r"\paragraph{Where summaries matter.}"]
    for b, item in data.items():
        d = item["new"]
        c = d["closing"]
        y = c["average"]
        mean = y["averages"]
        scores = ", ".join(f"{100*v['six']:.2f}" for v in y["seeds"])
        text.append(f"At {b}B, complete success with the original menu is "
                    + f"{100*c['menu']['averages']['six']:.2f}\\% on the same first decisions. "
                    + f"Using both readings gives {scores}\\% across the three runs. "
                    + f"At least one final statement lacks support on {100*mean['bad_any']:.2f}\\% of turns.")
    text.append("These limits concern the specified sources, costs and reply forms. Each row family "
                "has its own two-size guarantee. The limits give no joint guarantee across families or "
                "for new policies designed after inspection.")
    return "\n".join(text)+"\n"


def run(part, expanded):
    stamp, old = board.check(), prior.register()
    data = {b: read(b, part, expanded, stamp, old) for b in board.SIZES}
    tex = output(part, data, expanded)
    report = dict(plan=stamp, sources={str(b): x["records"] for b,x in data.items()},
                  text=checksum(tex), code=identity(str(Path(__file__))))
    if part == "test":
        seal.commit(ROOT/part/"table.json", report)
    (PAPER/"envelope.tex").write_text(tex)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=("dev", "test"))
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    run(args.part, args.extended or args.part=="test")
