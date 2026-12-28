"""Prepare auditable paired-search figures in the paper's own fonts."""
import argparse
import json
import math
from pathlib import Path

from .validation import ROOT
from .plots import PAPER

NAMES = {"original": "Net repairs", "skip-break": "No break cap", "predict": "Predicted gain"}


def input_rows(part):
    methods = ["original", "skip-break", "predict"] if part == "dev" else ["original", "predict"]
    data = []
    for size in (4,8):
        doc = json.loads((ROOT / f"{size}-{part}-scores.json").read_bytes())
        for m in methods:
            row = doc[m+"-orders"]
            linked, hidden = [row[k]["outcomes"]["joint"]*100 for k in ("paired","hidden")]
            s = row["contrast"]["joint"]
            assert s["n"]==256 and abs(linked-hidden-100*s["mean"])<1.e-9
            counts = [s[k] for k in ("loss","tie","win")]
            assert sum(counts)==256
            data.append((size,m,linked,hidden,counts))
    return data


def figure(part):
    data=input_rows(part)
    # Layout in centimetres. Both sizes share the same score scale.
    mn = 5*math.floor((min(min(u,v) for _,_,u,v,_ in data)-1)/5)
    mx = 5*math.ceil((max(max(u,v) for _,_,u,v,_ in data)+1)/5)
    step = 5 if mx-mn<=25 else 10
    lo, hi = 3.02, 7.26
    def point(x):
        return lo+(x-mn)*(hi-lo)/(mx-mn)
    text=[r"\begin{figure*}[t]",r"\centering",
          r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink]",
          r"\definecolor{sand}{HTML}{C46F37}",r"\definecolor{fog}{HTML}{DCE2E7}",
          r"\definecolor{ash}{HTML}{587389}"]
    def add(s):
        text.append(s)
    def label(x,y,msg,attrs=""):
        add(r"\node[inner sep=0pt,"+attrs+f"] at ({x:.4f},{y:.4f})"+"{"+msg+"};")
    def circle(x,y,linked):
        if linked:
            add(r"\fill[pine] "+f"({x:.4f},{y:.4f}) circle[radius=.083];")
        else:
            add(r"\draw[ash,line width=.95pt,fill=white] "+f"({x-.072:.4f},{y-.072:.4f}) rectangle ({x+.072:.4f},{y+.072:.4f});")
    def fill(a,b,y,c,h=.13):
        add(r"\fill["+c+"] "+f"({a:.5f},{y-h:.4f}) rectangle ({b:.5f},{y+h:.4f});")
    height=.5*(len(data)-1)+.27
    title=height+1.04
    for x,msg in [(0,"Ranking rule"), (lo,"All four correct"),(8.02,r"$\Delta$ (pp)"),
                  (9.22,"Linked ranking across 256 orders")]:
        label(x,title,msg,r"anchor=west,font=\sffamily\bfseries\footnotesize")
    y=height+.56
    circle(lo+.08,y,False)
    label(lo+.27,y,"Turn",r"anchor=west")
    circle(lo+2.27,y,True)
    label(lo+2.45,y,"Linked",r"anchor=west")
    for x,name,c in ((9.25,"Loss","sand"),(11,"Tie","fog"),(12.6,"Win","pine")):
        fill(x,x+.25,y,c,.105)
        label(x+.36,y,name,"anchor=west")
    label(15.94,y,"Wins",r"anchor=east,font=\sffamily\footnotesize\bfseries")
    for j in range(mn,mx+1,step):
        xx=point(j)
        add(r"\draw[ink!14,line width=.35pt] "+f"({xx:.4f},-.22)--({xx:.4f},{height+.23:.3f});")
        label(xx,-.43,str(j)+r"\%",r"font=\sffamily\scriptsize")
    for j in range(5):
        label(9.22+5.62*j/4,-.43,str(j*25)+r"\%",r"font=\sffamily\scriptsize")
    for j,(size,m,u,v,counts) in enumerate(data):
        y=height-.5*j-(.27 if size==8 else 0)
        if m=="original":
            label(.0,y,str(size)+"B",r"anchor=west,font=\sffamily\bfseries\footnotesize")
        if size==8 and m=="original":
            add(r"\draw[ink!20,line width=.44pt] (0,"+str(y+.385)+")--(15.94,"+str(y+.385)+");")
        label(.65,y,NAMES[m],"anchor=west")
        a,b=point(u),point(v)
        add(r"\draw[ash,line width=.9pt] "+f"({a:.4f},{y:.4f})--({b:.4f},{y:.4f});")
        # Offset colliding markers vertically. Horizontal positions stay exact.
        dy=.079 if abs(a-b)<.17 else 0.
        circle(b,y-dy,False)
        circle(a,y+dy,True)
        label(8.81,y,f"{u-v:+.1f}".replace("-",r"$-$"),"anchor=east")
        x=9.22
        for n,col in zip(counts,("sand","fog","pine"),strict=True):
            width=5.62*n/256
            if n:
                fill(x,x+width,y,col)
            x+=width
        label(15.94,y,str(counts[-1]),"anchor=east")
    p = "development" if part=="dev" else "held-out"
    note=("The middle row for each size removes just the cap on newly broken sets. "
          "This diagnostic uses development data only. " if part=="dev" else "")
    text += [r"\end{tikzpicture}",
             r"\caption{How the comparison depends on the ranking and approval rules. "
             r"Left, mean "+p+r" accuracy when the search sees group links (circle) or individual scores (square). "
             r"Center, the difference in percentage points. Right, outcomes of matched orders of the fitting pool. "
             +note+r"Each order reuses frozen model readings. The 256 orders do not increase the number of independent sources.}",
             r"\label{fig:gates-"+part+"}",r"\end{figure*}"]
    return "\n".join(text)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=["dev","test"])
    a=p.parse_args()
    (PAPER / f"gates-{a.part}.tex").write_text(figure(a.part))
