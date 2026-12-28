"""Emit the matched-call and single-request timing panels from sealed records."""
import argparse
import itertools
from pathlib import Path
from statistics import mean

from . import seal, live_vote as live, live_time
from .engine import checksum, identity
from .search import SEEDS, SIZES

DEST=Path("docs/paper/revisit")


def table(part):
    assert seal.read(live.ROOT/"plan.json")==live.scope()
    title={"dev":"Development","test":"Held-out"}[part]
    lines=[r"\begin{table}[t]\centering\small",
           r"\setlength{\tabcolsep}{2.5pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}\toprule",
           r"Size & Weights & None & Rev. & Used & Min.\\\midrule"]
    for b,m in itertools.product(SIZES, live.METHODS):
        records=[seal.read(live.ROOT/part/str(b)/f"{m}-{t}.json") for t in SEEDS]
        assert all(row["ledger"]==identity(live.entry(b,m,t)) for row,t in zip(records,SEEDS,strict=True))
        n=3*(768 if part=="dev" else 4096)
        costs={k:[x for r in records for x in r[k]] for k in ("calls","reversed","hindsight")}
        assert all(len(x)==n for x in costs.values())
        vals=[100*costs["calls"].count(0)/n]+[mean(costs[k]) for k in ("reversed","calls","hindsight")]
        label="Fixed" if m=="constant" else "Varying"
        lines.append(f"{b}B & {label} & {vals[0]:.1f} & {vals[1]:.3f} & {vals[2]:.3f} & {vals[3]:.3f}"+r"\\")
        print(part,b,m,n,"KiB",round(mean(r["reader_bytes"] for r in records)/1024,1),
              "excess",sum(r["overpayment"] for r in records), "costs",*(round(v,4) for v in vals))
    lines.extend([r"\bottomrule\end{tabular*}",
        r"\caption{"+title+r" decisions, pooling three runs. None gives the percentage with no model call. "
        r"Mean prompts per turn are for the smallest absolute weight first (Rev.), the largest first "
        r"(Used) and the best order with hindsight (Min.). All use identical stored readings.}"
        r"\label{tab:primal}\end{table}"])
    (DEST/"primal-counts.tex").write_text("\n".join(lines)+"\n")


def timing():
    lines=[r"\begin{table*}[t]\centering\small",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
           r"&& \multicolumn{4}{c}{All eligible prompts together}"
           r" &\multicolumn{4}{c}{One at a time with early exit}\\",
           r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
           r"Size & Weights & Calls & Tokens & Median & p95 & Calls & Tokens & Median & p95\\\midrule"]
    for b in SIZES:
        data=seal.read(live_time.OUTPUT/f"{b}.json")
        assert data["study"]==checksum(live_time.plan())
        print(b,"different actions",data["differences"])
        for m in live.METHODS:
            label="Fixed" if m=="constant" else "Varying"
            cells=[f"{b}B",label]
            for k in ("all","adaptive"):
                rec=data["summary"][m+"-"+k]
                assert rec["count"]==96
                print(m,k,rec)
                cells.extend((f'{rec["mean_calls"]:.2f}',f'{rec["mean_tokens"]:.0f}',
                              *(f"{x:.2f}" for x in rec["ms"])))
            lines.append(" & ".join(cells)+r"\\")
    lines.extend([r"\bottomrule\end{tabular*}",
           r"\caption{Single-turn latency in ms on a warm service, 32 development turns per seed. "
           r"Columns give mean model prompts, mean input and output tokens combined, "
           r"and the median and 95th percentile of elapsed time, including local processing.}"
           r"\label{tab:primal-time}\end{table*}"])
    (DEST/"primal-speed.tex").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    p.add_argument("--timing",action="store_true")
    a=p.parse_args()
    table(a.part)
    if a.timing:
        timing()
