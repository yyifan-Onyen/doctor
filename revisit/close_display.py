"""View from the exact integer frontier, no smoothing or freehand endpoints."""
from pathlib import Path

import numpy as np

from . import close_check as check, close_margin as audit, seal

PAPER = Path("docs/paper/revisit")


def make():
    report = seal.read(check.ROOT/"audit.json")
    assert audit.fingerprint(report) == check.STAMP
    out = [r"\begin{figure*}[t]\centering",
           r"\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,line join=round,text=ink,font=\sffamily\footnotesize]"]
    add = out.append
    left, right = .79, 15.23
    width = right-left
    def xy(r,v):
        return f"({left+width*r:.5f},{.132*v:.5f})"
    def note(r,y,txt,align="center",opt=""):
        add(r"\node[inner sep=.45pt,anchor="+align+","+opt+"] at "+xy(r,y)+" {"+txt+"};")
    def line(a,b,style):
        add(r"\draw["+style+"] "+a+" -- "+b+";")
    note(0,26.4,"Whole-set ranking minus individual ranking (percentage points)","west",
         r"font=\sffamily\bfseries\footnotesize")
    # Draw two specific attainable endpoints at every integer k. Remove only
    # collinear intermediate vertices along the exact piecewise-linear join.
    for b, ink in (("4","pine"),("8","brick")):
        row = report["models"][b]
        n,u = row["questions"],row["denominator"]
        def edge(name):
            v = np.array(row[name])
            use = [0,*(np.flatnonzero(np.diff(v,2))+1),n]
            dense = np.interp(np.arange(n+1),use,v[use])
            assert np.max(abs(dense-v)) < 1.e-9
            return [xy(i/n,v[i]*100/u) for i in use]
        top, bottom = edge("high"),edge("low")
        add(r"\fill["+ink+"!13] "+ " -- ".join(top+bottom[::-1])+" -- cycle;")
        for points in (top,bottom):
            add(r"\draw["+ink+",line width=.78pt] "+" -- ".join(points)+";")
    for y in (-10,0,10,20):
        line(xy(0,y),xy(1,y),"ink!62,line width=.44pt" if y==0 else "ink!23,line width=.28pt")
        note(-.009,y,f"$+{y}$" if y>0 else f"\x24{y}\x24","east")
    for pct in range(0,101,10):
        x = pct*.01
        line(xy(x,-16.4),xy(x,-17.0),"ink!60,line width=.42pt")
        note(x,-18.8,str(pct)+r"\%")
    line(xy(0,-16.4),xy(1,-16.4),"ink!60,line width=.42pt")
    note(.5,-22.4,"Fraction of the 2,048 warranted replies summarized incorrectly")
    for b, color, y in (("4","pine",23.15),("8","brick",-14.3)):
        r = report["models"][b]
        values = r["uniform"]
        count = r["questions"]
        u = r["denominator"]
        # Curved reference line. Use every eighth point and verify display accuracy.
        idx = np.arange(0,count+1,8)
        assert np.max(abs(np.interp(np.arange(count+1),idx,np.array(values)[idx])-values))*100/u < .002
        pts = [xy(j/count,values[j]*100/u) for j in idx]
        add(r"\draw["+color+r"!88!black,dash pattern=on 2.6pt off 1.8pt,line width=.93pt] "+
            " -- ".join(pts)+";")
        x = r["errors"]/count
        h = r["observed"]*100/u
        point = xy(x,h)
        corner = xy(x+.020,y)
        line(point,corner,color+"!90,line width=.56pt")
        line(corner,xy(x+.040,y),color+"!90,line width=.56pt")
        add(r"\filldraw[fill="+color+r",draw=white,line width=.75pt] "+point+" circle (2.46pt);")
        note(x+.047,y,f"Observed \x24{h:+.2f}\x24","west","text="+color+"!90!black")
    note(.50,15.55,"4B","center",r"font=\sffamily\bfseries\small,text=pine!90!black")
    note(.50,-8.65,"8B","center",r"font=\sffamily\bfseries\small,text=brick!90!black")
    line(xy(.696,26.4),xy(.755,26.4),"ink!87,dash pattern=on 2.6pt off 1.8pt,line width=.93pt")
    note(.766,26.4,"Uniform placement","west")
    add(r"\end{tikzpicture}")
    add(r"""\caption{A shared final policy can change the size of the effect. The shaded bands give the two attainable extremes for each total number of mistakes on the direct replies. Points mark the frozen final models. The dashed lines average uniformly over placements of that many errors. These are sensitivity ranges on the evaluation set, not confidence intervals. Edges join adjacent integer counts.}
\label{fig:final-frontier}
\end{figure*}""")
    paper = PAPER/"close-plot.tex"
    paper.write_text("\n".join(out)+"\n")
    print(paper, len(out), paper.stat().st_size)


if __name__ == "__main__":
    make()

