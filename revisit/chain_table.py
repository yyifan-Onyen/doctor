"""All rates from the frozen complete-procedure receipts."""
import argparse
from pathlib import Path
from statistics import mean

from . import closure_chain as chain, seal
from .engine import checksum
from .search import SIZES

PAPER=Path("docs/paper/revisit")
LABELS=("Menu","Item only","Forward","Reverse","Both","Syntax")


def rate(y):
    return f"{y*100:.2f}"


def table(part):
    plan=chain.register()
    label="development" if part=="dev" else "test"
    data={}
    for b in SIZES:
        if part=="test":
            seal.finished(b)
        doc=seal.read(chain.ROOT/part/f"{b}.json")
        assert doc["plan"]==checksum(plan) and (doc["size"],doc["part"])==(b,part)
        data[b]=doc
    assert data[4]["n"]==data[8]["n"] and data[4]["source"]==data[8]["source"]
    s=[r"\begin{table}[t]\centering\small",r"\setlength{\tabcolsep}{2pt}",
       r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr@{}}\toprule",
       r" & Summary & One & Six & Error\\\midrule"]
    all_labels=zip(chain.CLOSERS,LABELS,strict=True)
    pairs=list(all_labels)
    for b in SIZES:
        if b==8:
            s.append(r"\addlinespace[3pt]")
        for i,(tag,title) in enumerate(pairs):
            z=data[b]["policies"][chain.REFERENCE+"/"+tag]
            for metric in ("single","six","bad_any"):
                assert abs(z["mean"][metric]-mean(x[metric] for x in z["seeds"]))<1.e-12
            row=[str(b)+"B" if i==0 else "",title]+[rate(z["mean"][key]) for key in ("single","six","bad_any")]
            s.append(" & ".join(row)+r"\\")
        print(b,"max gap",data[b]["envelope"]["gap"],"upper",data[b]["envelope"]["upper"])
    s.extend([r"\bottomrule\end{tabular*}",
       r"\caption{Complete interviews with the window reader on "+f"{data[4]['n']:,} "+label+r" sources (\%). "
       r"One uses an explicit reply. Six requires success on every reply. Error counts turns on which at least "
       r"one reply can lead to a false final claim. All rows use identical first actions.}",
       r"\label{tab:complete-path}\end{table}"])
    (PAPER/"chain-main.tex").write_text("\n".join(s)+"\n")
    rows=[r"\begin{table*}[t]\centering\small",r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
          r" & & \multicolumn{3}{c}{Full success, six replies}&\multicolumn{2}{c}{Source}&\multicolumn{3}{c}{Turn}\\",
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(l){8-10}",
          r" & First reader & 27 & 37 & 47 & First & Full & Ask & Wrong & Error\\\midrule"]
    for b in SIZES:
        if b==8:rows.append(r"\addlinespace")
        for i,(tag,title) in enumerate(zip(chain.READERS,("Key and numbers","No window","Window, set","Window, turn","Adaptive, set"),strict=True)):
            v=data[b]["policies"][tag+"/"+chain.PRIMARY]
            fields=[str(b)+"B" if i==0 else "",title]+[rate(s["six"]) for s in v["seeds"]]
            fields+=[rate(v["mean"][k]) for k in ("first","six","ask","wrong_question","bad_mean")]
            rows.append(" & ".join(fields)+r"\\")
    rows.extend([r"\bottomrule\end{tabular*}",
       r"\caption{First readers followed by the same local check in both orders. All rates are percentages on the "
       +label+r" set. First and Full refer to complete sources before and after requiring all six replies. "
       r"Ask counts turns with a question. Wrong counts questions about the wrong item per turn. "
       r"Error averages unsupported final claims over all turns and the six replies, counting a direct closure "
       r"once in each condition. No window is the combined reader in Table~\ref{tab:closing}.}",
       r"\label{tab:complete-seeds}\end{table*}"])
    (PAPER/"chain-seeds.tex").write_text("\n".join(rows)+"\n")
    if part=="test":
        names=["4B","8B"]
        a,c=[rate(data[i]["envelope"]["upper"])+r"\%" for i in SIZES]
        detail=(f"Across the {data[4]['envelope']['count']} frozen first readers, the one-sided upper limits "
                f"on the gain available to an alternative with unrestricted closing are {a} at {names[0]} and "
                f"{c} at {names[1]}, in absolute success probability. These limits condition on the fitted "
                "models and assume independent sources.")
        (PAPER/"chain-gap.tex").write_text(detail+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    table(p.parse_args().part)

