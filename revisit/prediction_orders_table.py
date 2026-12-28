"""Read back the predictive comparison on all fixed orders."""
from pathlib import Path

from . import predictive_results as model
from . import seal

PAPER=Path("docs/paper/revisit")
NAMES=("Linked vs. turn","Linked only","Turn only","Change in gap")


def display():
    d=seal.read(model.combined("test"))
    assert d["program"]==model.identity(model.__file__)
    assert d["records"]==[model.checksum(seal.read(model.file(b,"test"))) for b in (4,8)]
    s=[r"\begin{table*}[t]\centering\small",
       r"\setlength{\tabcolsep}{2pt}",
       r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule",
       r"Size & Contrast & Four [95\% SI] & Full [95\% SI] & Turn [95\% SI] & Error [95\% SI] & Positive\\\midrule"]
    for b in (4,8):
        if b==8:s.append(r"\addlinespace[4pt]")
        for i,c in enumerate(model.CONTRASTS):
            cells=[str(b)+"B" if i==0 else "",NAMES[i]]
            for m in model.M:
                z=d["contrasts"][f"{b}-{c}-{m}"]
                cells.append("$"+rf"{100*z['mean']:+.2f}\,[{z['low']*100:.2f},{z['high']*100:.2f}]$")
                if m=="joint":
                    wins=z["sign"][0]
                    assert sum(z["sign"])==576
            cells.append(str(wins))
            s.append(" & ".join(cells)+r"\\")
    s.extend([r"\bottomrule\end{tabular*}",
              r"\caption{Predicting approval. The first row at each size compares linked with turn search under the "
              r"predictive ranking. The next two compare predictive with original ranking within each search. "
              r"The last reports the change in the linked advantage. All differences are in points on held-out data, "
              r"averaged over 576 orders and 256 assignments. Positive counts block orders with a positive difference "
              r"on Four after averaging the assignments. Intervals are simultaneous over the 32 reported differences.}",
              r"\label{tab:prediction-order}\end{table*}"])
    (PAPER/"prediction-orders.tex").write_text("\n".join(s)+"\n")


if __name__=="__main__":display()
