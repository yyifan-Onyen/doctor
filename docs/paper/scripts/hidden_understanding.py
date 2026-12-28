"""Milestone "cycle" for the judge, next to the hidden understanding of the simulated patient. Writes tables/understanding.tex.

  python scripts/hidden_understanding.py RUN [--split test] [--judge oss] [--seed 0]

Definition. For the judge, a course shows the cycle when it has a patient quote for each evidence item of the milestone (relief,
keeps_going). The evidence is complete at the patient turn t = max over items of the first turn quoted for that item.
We read the simulator's score "understanding" at turn t, the state from which that patient reply was written, and count the
courses where it is at least 6. Below 6 the simulator is told to be unsure how the habit keeps the fear going (mgate/patient.py).
analyze_harness.py prints another count: milestones that MGate itself credited, at the turn of the credit.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.dont_write_bytecode = True
from mgate.play import RUNS  # noqa: E402
from mgate.table import Table  # noqa: E402

LEVEL = 6
NAMES = {"vanilla": r"\sys{Vanilla}", "protocol": r"\sys{Protocol}", "cot": r"\sys{CoT}", "refine": r"\sys{Refine}", "a_act": r"\sys{Checklist}", "mgate": r"\MGate{}"}
POOLS = {"qwen4b": "Qwen3-4B", "qwen8b": "Qwen3-8B"}

p = argparse.ArgumentParser()
p.add_argument("run")
p.add_argument("--split", default="test")
p.add_argument("--judge", default="oss")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
items = Table("ocd").by["cycle"]["evidence"]
assert all(e.get("count", 1) == 1 for e in items)
got, size = {}, set()
for pool in POOLS:
    for system in NAMES:
        f = RUNS / a.run / f"ocd-{a.split}-{pool}-{system}-s{a.seed}.jsonl"
        marks = {x["persona"]: x["milestones"]["quotes"] for x in map(json.loads, f.with_suffix(f".judge-{a.judge}.jsonl").open())}
        shown = high = ever = n = 0
        for d in map(json.loads, f.open()):
            T, q = d["turns"], marks[d["persona"]]
            first = [min((x["turn"] for x in q.get(f"cycle.{e['id']}", [])), default=None) for e in items]
            n += 1
            ever += max(x["state"]["understanding"] for x in T if x["role"] == "P") >= LEVEL
            if None not in first:
                t = T[max(first)]
                assert t["role"] == "P"
                shown += 1
                high += t["state"]["understanding"] >= LEVEL
        got[pool, system] = (shown, high, ever)
        size.add(n)
        print(f"{pool} {system:9} n={n}  cycle shown for the judge {shown:3}, of these understanding >= {LEVEL} at that turn {high:3}, below {shown - high:3} | patients who ever reach {LEVEL}: {ever}")
n, = size
rows = [f"{name} & " + " & ".join(str(v) for pool in POOLS for v in got[pool, s]) + r" \\" for s, name in NAMES.items()]
out = Path(__file__).resolve().parents[1] / "tables" / "understanding.tex"
out.write_text(f"% Written by scripts/hidden_understanding.py {a.run}\n" + r"""\begin{table*}[t]
\centering\small
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & \multicolumn{3}{c}{Qwen3-4B} & \multicolumn{3}{c}{Qwen3-8B} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
\textbf{System} & Shown & and level $\geq 6$ & Ever $\geq 6$ & Shown & and level $\geq 6$ & Ever $\geq 6$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{The cycle and the hidden understanding, in number of """ + str(n) + r""" OCD patients (unplanned analysis). \emph{Shown}: the judge finds patient quotes for both evidence items of the milestone. \emph{And level $\geq 6$}: courses among these in which the hidden understanding was at least 6 at the patient turn that completed the evidence, that is, the later of the first quotes for the two items. \emph{Ever $\geq 6$}: patients who reach this level at any turn. Below 6 the simulated patient is told to be unsure how the ritual keeps the fear going. The hidden score follows the rules in Table~\ref{tab:state}, which we wrote, so it is not independent proof of understanding.}
\label{tab:understanding}
\end{table*}
""")
print("wrote", out)
