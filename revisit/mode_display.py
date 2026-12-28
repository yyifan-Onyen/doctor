"""A paired categorical matrix and a source-level histogram, in native paper fonts."""
import argparse
from math import sqrt
from pathlib import Path

from . import mode_audit as audit
from .engine import checksum
from .seal import read

PAPER=Path("docs/paper/revisit")


def fetch(part,name):
    f,=(audit.ROOT/part/name/"reports").glob("*.json")
    report=read(f)
    assert f.stem==checksum(report)==checksum(audit.evaluate(part,name))
    return report


def picture(r):
    assert tuple(r["categories"])==audit.STATES
    m=r["changes"]
    h={int(k):v for k,v in r["source_dist"].items()}
    n=sum(h.values())
    assert sum(map(sum,m))==n*4==r["left"]["n"]==r["right"]["n"]
    assert sum(k*v for k,v in h.items())==r["right"]["hit"]-r["left"]["hit"]
    out=[r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}[x=1cm,y=1cm,font=\small,text=ink]
\node[anchor=west,inner sep=0pt] at (0,4.43) {\textbf{A}\quad From a forced start to ordinary generation};
\node[anchor=west,inner sep=0pt] at (8.24,4.43) {\textbf{B}\quad Change within each source};
\node[anchor=west,inner sep=0pt,font=\footnotesize] at (0,3.95) {Count of items by result in two option orders};
\node[anchor=west,inner sep=0pt,font=\footnotesize] at (8.24,3.95) {Number of sources};
\node[anchor=west,inner sep=0pt,font=\footnotesize\itshape] at (0,3.24) {Forced start};
\node[anchor=south,font=\footnotesize\itshape] at (4.65,3.31) {Ordinary generation};
\draw[ink!45,thin] (2.09,3.29)--(7.22,3.29);"""]
    heads=["Right","Wrong","Fixed","Unsure","Invalid"]
    rows=["Both right","Both wrong","Fixed letter","Unsure","Invalid"]
    peak=max(map(max,m))
    for j,name in enumerate(heads):
        out.append(rf"\node[font=\footnotesize] at ({2.60+1.025*j:.3f},3.04) {{{name}}};")
    for i,(row,name) in enumerate(zip(m,rows,strict=True)):
        y=2.54-0.50*i
        out.append(rf"\node[anchor=west,inner sep=0pt,font=\footnotesize] at (0,{y:.3f}) {{{name}}};")
        for j,v in enumerate(row):
            x=2.60+1.025*j
            tone="pine" if j==0 else "ink"
            intensity=7+round(93*sqrt(v/peak)) if v else 3
            fg="white" if intensity>=64 else ("ink" if v else "ink!42")
            out.append(rf"\fill[{tone}!{intensity}] ({x-.50:.3f},{y-.234:.3f}) rectangle ({x+.50:.3f},{y+.234:.3f});")
            out.append(rf"\node[text={fg},font=\footnotesize] at ({x:.3f},{y:.3f}) {{{v}}};")
    y0=.67
    scale=2.34 / max(h.values())
    for step in range(-4,5):
        x=8.58+.755*(step+4)
        freq=h.get(step,0)
        text=f"{step:+d}" if step else "0"
        color="brick" if step<0 else ("pine" if step>0 else "sea!52")
        high=y0+freq*scale
        if freq:
            out.append(rf"\fill[{color}] ({x-.28:.3f},{y0:.2f}) rectangle ({x+.28:.3f},{high:.4f});")
        fg="ink" if freq else "ink!45"
        out.append(rf"\node[font=\footnotesize,text={fg},anchor=south,inner sep=2.5pt] at ({x:.3f},{high:.4f}) {{{freq}}};")
        out.append(rf"\node[font=\footnotesize] at ({x:.3f},0.42) {{${text}$}};")
    out.extend([r"""\draw[ink!70,thin] (8.23,.67)--(14.98,.67);
\node[font=\footnotesize] at (11.6,0.02) {Additional items correct out of four};
\end{tikzpicture}""",
        r"\caption{The same GPT-OSS-120B reader with two starts. For each of "
        +f"{n*4:,}"+r" items, we swap the two object options and keep both uncertainty options fixed. "
        r"\textbf{A} Each item contributes to one cell. Fixed means choosing the same object letter twice "
        r"and thus two different objects. Invalid takes precedence over an uncertainty response. "
        r"\textbf{B} We count an item as correct only when both choices are right. Each source contributes once.}",
        r"\label{fig:channel}\end{figure*}"])
    return "\n".join(out)+"\n"


def brief(first):
    d=first
    u,v=d["left"],d["right"]
    r=d["stats"]
    assert d["marker"]==3 and d["part"]=="test" and d["scope"]=="first"
    assert (u["n"],u["hit"],v["hit"])==(512,13,455)
    assert u["counts"]["fixed"]==277 and v["counts"]["fixed"]==31
    assert d["source_dist"].get("0")==1 and min(map(int,d["source_dist"]))==0
    assert (d["word_flip"]["k"],d["source_flip"]["residual"])==(439,14)
    assert (u["choices"].get("B"),u["choices"].get("A"))==(725,16)
    assert (u["joint"],v["joint"])==(0,93)
    return rf"""On 128 held-out sources the reader identifies the right object in both orders on {u['hit']} of {u['n']} items with a forced start and {v['hit']} with ordinary generation. The difference is {100*r['delta']:.2f} points (95\% interval $[{100*r['lo']:.2f},{100*r['hi']:.2f}]$). All but one source improve. The remaining source ties. The reader solves all four items in {u['joint']} and {v['joint']} sources. The two modes consume {u['tokens']/1024:.1f} and {v['tokens']/1024:.1f} generated tokens per call. This is a comparison at equal token limits with different realized costs.
"""


def main():
    p=argparse.ArgumentParser()
    p.add_argument("result",choices=("first","rest"))
    phase=p.parse_args().result
    r=fetch("test",phase)
    (PAPER/"channel-plot.tex").write_text(picture(r))
    if phase=="first":
        (PAPER/"channel-summary.tex").write_text(brief(r))


if __name__=="__main__":
    main()
