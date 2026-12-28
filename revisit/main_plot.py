"""Source bootstrap intervals and the separate directional risk gate."""
import argparse
import math

from .main_result import SAVE, PAPER
from .search import SIZES
from .seal import read

ROWS=(("joint","All four"),("hit","Per turn"),("full","Complete"),("unsupported","Error"))


def draw(part):
    record=read(SAVE/part/"numbers.json")
    assert record["part"]==part
    analysis=[record["audit"][str(b)]["primary"] for b in SIZES]
    vals=[x*100 for study in analysis for k,_ in ROWS for row in (study["contrasts"][k],)
          for x in [row["lo"], row["hi"],row["upper"],*row["deltas"]]]
    step=5 if max(vals)-min(vals)<27 else 10
    minimum=min(-step,math.floor(min(vals)/step)*step)
    maximum=max(step,math.ceil(max(vals)/step)*step)
    lines=[r"\begin{figure*}[t]\centering",
           r"\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,text=ink,font=\sffamily\footnotesize]"]

    def segment(x,y,a,z,style):
        lines.append(rf"\draw[{style}] ({x:.5f},{y:.5f})--({a:.5f},{z:.5f});")

    def label(x,y,s,place="center",opt=""):
        lines.append(rf"\node[inner sep=0pt,anchor={place},{opt}] at ({x:.5f},{y:.5f}) {{{s}}};")

    def dot(x,y,r,style):
        lines.append(rf"\filldraw[{style}] ({x:.5f},{y:.5f}) circle ({r}pt);")

    bold=r"font=\sffamily\bfseries\footnotesize"
    thin=r"font=\sffamily\footnotesize"
    for j,(_,name) in enumerate(ROWS):
        label(1.57,2.25-.58*j,name,"east")
    for t,study in enumerate(analysis):
        left=1.96+7.04*t
        right=left+3.98

        def locate(x):
            return left+(x*100-minimum)/(maximum-minimum)*(right-left)

        label(left,2.77,f"Qwen3-{SIZES[t]}B","west",bold)
        label(right+.16,2.77,r"$\Delta$ [95\% CI]","west",bold)
        for x in range(minimum,maximum+1,step):
            a=locate(x/100)
            segment(a,.23,a,2.5,"ink!65,line width=.52pt" if not x else "ink!18,line width=.34pt")
            label(a,.08,"$"+format(x,"+d")+"$" if x else "$0$",opt=thin)
        for j,(field,_) in enumerate(ROWS):
            z=study["contrasts"][field]
            mid=2.25-.58*j
            u,v,o=map(locate,(z["lo"],z["hi"],z["delta"]))
            hue="brick" if field=="unsupported" else "pine"
            segment(u,mid,v,mid,hue+"!85,line width=1.5pt")
            for end in (u,v):
                segment(end,mid-.07,end,mid+.07,hue+",line width=.7pt")
            dot(o,mid,2.32,"draw=white,fill="+hue+",line width=.44pt")
            for i,p in enumerate(z["deltas"]):
                a=locate(p)
                dot(a,mid-.131-.035*(i-1),1.30,"draw=ink!88,fill=white,line width=.53pt")
            label(right+.15,mid,"$"+format(100*z["delta"],"+.1f")+r"\,["+format(100*z["lo"],".1f")+
                  r",\,"+format(100*z["hi"],".1f")+"]$","west")
        adj=study["holm"]
        label(right,2.77,r"Holm $p"+("<.001$" if adj<.001 else "="+format(adj,".3f")+"$"),"east",thin)
    stage="Development" if part=="dev" else "Held-out"
    lines.append(r"\end{tikzpicture}")
    lines.append(rf"""\caption{{{stage} differences in percentage points for linked minus turn search.
Solid dots show means and bars show 95\% paired bootstrap intervals over sources. Open circles give
the three individual seed differences. Lower is better for unsupported closures (Error).
Holm adjustment applies to the two tests of four-decision success. The risk check uses a separate
one-sided upper limit.}}
\label{{fig:main-estimate}}\end{{figure*}}""")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    (PAPER/"menu-interval.tex").write_text(draw(p.parse_args().part))
