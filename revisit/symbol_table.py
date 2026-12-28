"""Present accepted readers and fixed ablations on all order/meaning changes."""
from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np

from . import symbol_cases as trial, symbol_results as study
from . import symbol_verify as verify, seal
from .engine import checksum, identity

PAPER = Path("docs/paper/revisit")
LABEL = {"turn":"Turn rank","set":"Set rank","endpoints":"Ends only",
         "manual":"Original rule","path":"Follow links","local":"One query","three":"Three queries"}


def verified(stamp):
    assert re.fullmatch(r"[a-f0-9]{64}",stamp)
    d = seal.read(study.ROOT/(stamp+".json"))
    assert checksum(d)==stamp and d["design"]==verify.SPEC
    assert d["code"]==identity(study.__file__)
    checked = [seal.read(p) for p in (trial.ROOT/"check").glob("*.json")]
    for b in trial.SIZES:
        item = seal.read(study.ROOT/f"{b}.json")
        assert item["table"]==d["table"][str(b)]
        assert checksum(item)==d["provenance"][str(b)]
        assert any(x.get("record")==checksum(item) and x["code"]==identity(verify.__file__)
                   and x["calls"]==7*3*16384 for x in checked)
        levels = d["table"][str(b)]
        assert set(levels)==set(LABEL)
        for arm,r in levels.items():
            np.testing.assert_allclose(r["average"],np.mean(r["joint"]))
            np.testing.assert_allclose(r["all_correct"],sum(r["all_seeds"])/768.)
            assert r["all_correct"]<=min(r["both_stable"],r["both_flips"])
            if arm=="path":
                assert all(r["all_correct"]==x for x in r["joint"])
            if arm=="endpoints":
                assert r["all_correct"]==r["both_stable"]==r["both_flips"]==0.
        gap = 100*(levels["set"]["joint"][0]-levels["turn"]["joint"][0])
        move = 100*(levels["set"]["one_order"]-levels["turn"]["one_order"])-gap
        for suffix,v in zip(("gap","delta"),(gap,move)):
            iv = d["grouped"]["intervals"][f"{b}-{suffix}"]
            np.testing.assert_allclose(iv[0],v,atol=1.e-8)
            assert iv[1]<=v+1.e-8 and iv[2]>=v-1.e-8
            print(b,suffix," ".join(f"{x:+.3f}"for x in iv))
    assert d["grouped"]["n"]==256 and d["grouped"]["samples"]==20000
    return d["table"]


def table(dat):
    lines = [r"\begin{table*}[t]\centering\small",
             r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrr@{}}\toprule",
             r"& &\multicolumn{3}{c}{Per turn} &\multicolumn{3}{c}{Four together}&\multicolumn{3}{c}{Across all forms}\\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
             r"Size & Reader & Key & Event & Action & Start & Reorder & Mean & Stable & Flip & Correct\\\midrule"]
    for b in trial.SIZES:
        if b==8:
            lines.append(r"\midrule")
        for j,m in enumerate(("turn","set","endpoints","manual","local","three","path")):
            if j==2:
                lines.append(r"\addlinespace[.35em]")
            r = dat[str(b)][m]
            vals = [np.mean(r[k]) for k in ("key","event","first")]
            vals.extend([r["joint"][0],r["one_order"],r["average"]])
            vals.extend(r[k] for k in ("both_stable","both_flips","all_correct"))
            assert all(0<=x<=1 for x in vals)
            cells = [f"{b}B" if j==0 else "",LABEL[m],*[f"{v*100:.2f}" for v in vals]]
            lines.append(" & ".join(cells)+r"\\")
    lines += [r"\bottomrule\end{tabular*}",
              r"\caption{Indirect descriptions in 256 held-out interviews per run (\%). Within each size, "
              r"the five lower rows share a fitted event reader. Per-turn results average all 16 variants. "
              r"Start uses the original key, Reorder exchanges assertions in one sentence, and Mean averages "
              r"all 16 four-turn scores. The last three columns require every order comparison to preserve the selected object, "
              r"every single symbol exchange to switch it, or all 64 actions to be correct, respectively.}",
              r"\label{tab:wordorder}\end{table*}"]
    return "\n".join(lines)+"\n"

def grid(dat):
    steps = ("None","First","Second","Both")
    order = (0,2,1,3)
    cols = ("turn","set","endpoints","path")
    lines = [r"\begin{figure*}[t]\centering",
             r"\begin{tikzpicture}[x=.98cm,y=1cm,font=\sffamily\footnotesize,text=ink,line cap=round]"]
    def mark(x,y,s,style=""):
        lines.append(fr"\node[inner sep=.15pt,{style}] at ({x:.3f},{y:.3f}) {{{s}}};")

    def strip(x,y,w,h,color):
        lines.append(fr"\fill[{color}] ({x:.3f},{y:.3f}) rectangle ++({w:.3f},{h:.3f});")

    mark(.0,5.27,"Reorder",r"anchor=west,font=\sffamily\bfseries\footnotesize")
    mark(.0,4.85,"sentence",r"anchor=west")
    mark(8.74,5.81,"Exchange the two symbol names in which sentence?",
         r"font=\sffamily\small\bfseries")
    for i,arm in enumerate(cols):
        x0=1.78+3.62*i
        color = "sea" if i<2 else "pine"
        strip(x0,5.44,3.33,.017,color)
        mark(x0+1.665,5.18,LABEL[arm],fr"font=\sffamily\small\bfseries,text={color}")
        for j,title in enumerate(("None","1","2","Both")):
            mark(x0+.415+j*.835,4.77,title)
        for h,b in enumerate(trial.SIZES):
            y0=4.35-2.39*h
            if i==0:
                mark(.16,y0-.75,fr"{b}B",r"rotate=90,font=\sffamily\small\bfseries")
            data=np.array(dat[str(b)][arm]["joint"]).reshape(4,4)
            for u,k in enumerate(order):
                y=y0-.50*u
                if i==0:
                    mark(1.55,y,steps[u],"anchor=east")
                for v,l in enumerate(order):
                    x=x0+.835*v
                    z=data[k,l]
                    shade=round(8+92*z)
                    strip(x,y-.224,.80,.457,f"{color}!{shade}")
                    ink="white" if shade>=68 else "black"
                    mark(x+.4,y,f"{z*100:.0f}",fr"text={ink},font=\sffamily\small")
    lines.extend([r"\end{tikzpicture}",
                  r"\caption{When does word order matter? Each cell is the percentage of four-turn sets solved "
                  r"under the indicated reordering and exchange of symbols. Darker cells indicate higher scores. "
                  r"Within a column, rows keep the object--symbol and color--symbol assignments fixed. "
                  r"The two inner columns swap symbols in just the indicated sentence, changing the correct object. The outer columns preserve it. "
                  r"Ends only and Follow links share the same account reader.}",
                  r"\label{fig:wordorder}\end{figure*}"])
    return "\n".join(lines)+"\n"


def main(stamp):
    data = verified(stamp)
    for fname,build in (("symbol-table",table),("symbol-plot",grid)):
        text = build(data)
        (PAPER/(fname+".tex")).write_text(text)
        print(fname,checksum(text))
    for b in trial.SIZES:
        for m in LABEL:
            q = data[str(b)][m]
            print(b,m,*(round(x*100,3) for x in [q["joint"][0],q["one_order"],q["average"],
                   q["both_stable"],q["both_flips"],q["all_correct"]]),q["all_seeds"])


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("stamp")
    main(p.parse_args().stamp)
