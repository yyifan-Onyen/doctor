"""Exact-echo secondary results, always alongside strict option parsing."""
from pathlib import Path

from . import copy_check,seal
from .engine import checksum

TARGET=Path("docs/paper/revisit/echo-counts.tex")
LABELS=("Joint keys","Split keys","Generated","Fixed","Crossed")


def render():
    result=seal.read(copy_check.ROOT/"count.json")
    d=copy_check.design()
    assert result["protocol"]==checksum(d)
    pairs=[("twice","atomic","parallel"),("direct2","separate","quote"),("direct2","separate","rename-anon")]
    lines=[r"""\begin{table*}[t]\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrrrr@{}}
\toprule
& \multicolumn{2}{c}{Calibration} &\multicolumn{4}{c}{Evaluation}&\multicolumn{3}{c}{4B} & \multicolumn{3}{c}{8B}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}
Bank & Strict & Copy & Echoes & Invalid & Strict & Copy & Full & Split & Other & Full & Split & Other\\
\midrule"""]
    for title,key in zip(LABELS,copy_check.DATA,strict=True):
        row=result["tables"][key]
        a,b,n=row["controls"]
        counts=row["counts"]
        units=d["units"][key]
        assert row["parent"]==checksum(seal.read(copy_check.DATA[key]/"audited.json"))
        total=counts["total"]
        v=[title,f"{a}/{n}",f"{b}/{n}",f"{counts['echo']}/{total}",str(counts["invalid"]),
           f"{len(row['strict'])}/{units}",f"{len(row['passed'])}/{units}"]
        is_link=key in copy_check.LINKS
        names=pairs[0 if is_link else 2 if key=="crossed" else 1]
        for size in ("4","8"):
            s=row["outcomes"][size]
            for k in names:
                value=s["totals"][k]["complete"] if is_link else s[k]
                v.append(str(value) if row["passed"] else "--")
        lines.append(" & ".join(v)+r"\\")
        print(key,*v[1:])
        if key=="separate":lines.append(r"\addlinespace[2pt]")
    lines.append(r"""\bottomrule
\end{tabular*}
\caption{Scorer sensitivity on development diagnostics. Strict requires a letter with at most a period. Copy also accepts an exact repetition of the selected option and its letter. Echoes counts judgments rescued this way. Invalid counts those still malformed. The next two columns count units passing every check. Scores at right count successes on the Copy subset. Full uses two whole-input readings. Split uses two local judgments. Other uses mention order for keys, the quotation rule for the next two banks and neutral names with masking for the last bank.}
\label{tab:option-echo}\end{table*}""")
    TARGET.write_text("\n".join(lines)+"\n")


if __name__=="__main__":render()
