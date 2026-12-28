"""Place the two losses on common footing for the three fixed reader families."""
import argparse
from statistics import fmean

from .engine import checksum, identity
from . import main_result as m, seal

FAMILIES = (
    ("Edit search","hidden","paired"),
    ("Window","local/constant-individual","local/constant-joint"),
    ("Choice of views","calibrated-hidden","calibrated-paired"),
)


def score(r,n):
    assert len(r["joint"])==3
    estimates=[]
    for row,seed in zip(r["joint"],r["runs"],strict=True):
        assert set(row)<= {0,1} and len(row)==n
        estimates.append(fmean(row))
        assert abs(estimates[-1]-seed["joint"])<1e-10
    return estimates


def run(part):
    path=m.SAVE/part/"numbers.json"
    src=seal.read(path)
    assert src["part"]==part
    n=192 if part=="dev" else 1024
    rows=[r"\begin{table*}[t]\centering\small",
          r"\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
          r" & & \multicolumn{3}{c}{Difference by run} & \multicolumn{3}{c}{Four correct} & \multicolumn{2}{c}{Complete}\\",
          r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-10}",
          r"Size & Reader & 27 & 37 & 47 & Turn & Set & Difference & Turn & Set\\\midrule"]
    for b in ("4","8"):
        if b=="8":rows.append(r"\addlinespace[3pt]")
        for j,(label,left,right) in enumerate(FAMILIES):
            h,a=(src["fields"][b][k]for k in (left,right))
            v,w=(score(x,n)for x in (h,a))
            diffs=[x-y for x,y in zip(w,v,strict=True)]
            assert abs(fmean(diffs)-a["average"]["joint"]+h["average"]["joint"])<1.e-12
            s=[b+"B" if j==0 else "",label]
            s+=[f"{100*x:+.2f}"for x in diffs]
            s+=[f"{100*fmean(x):.2f}"for x in (v,w)]
            s.append(f"{100*fmean(diffs):+.2f}")
            s+=[f"{100*x['average']['full']:.2f}"for x in (h,a)]
            rows.append(" & ".join(s)+r"\\")
            print(part,b," ".join(s[1:]))
    label="held-out" if part=="test" else "development"
    rows += [r"\bottomrule\end{tabular*}",
             r"\caption{Ranking or fitting with turn and set objectives on the "+label+r" sources (\%). "
             r"Differences are set minus turn in points of four-correct success. Complete uses the same "
             r"menu for the final summary with a single reply. Only the first pair of policies for each "
             r"size belongs to the primary test. The other pairs probe dependence on the representation.}",
             r"\label{tab:view-gains}\end{table*}"]
    dest=m.PAPER/"greedy-values.tex"
    dest.write_text("\n".join(rows)+"\n")
    note=dict(source=identity(path),table=identity(dest),script=identity(__file__),split=part)
    seal.commit(m.SAVE/part/("views-"+checksum(note)+".json"),note)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("dev","test"))
    run(parser.parse_args().part)

