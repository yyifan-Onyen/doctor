"""Print the paired changes, original component contributions and breakdown by key family."""
from pathlib import Path
import argparse
import re

from . import key_effects as fx, key_switch as keys, seal
from .engine import checksum, identity

PAPER=Path("docs/paper/revisit")
NAMES=["Fit","Dev.","Test"]


def f(x):
    return "$"+("0.00" if abs(x)<.005 else f"{x:+.2f}")+"$"


def ci(x):
    return "$["+",".join(f"{a:.2f}"for a in x[1:])+"]$"


def table(doc):
    lines=[
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllrrrrrrrr@{}}\toprule",
        r" & & & \multicolumn{3}{c}{Set minus turn (points)} & \multicolumn{3}{c}{Change in gap (points)} & \multicolumn{2}{c}{95\% interval for change}\\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
        r"Source & Size & Key & Gap & Key & Event & Total & Key & Event & Source & Topic\\\midrule"]
    for part,title in (("dev","Dev."),("test","Test")):
        u=doc["parts"][part]
        m=keys.ORIGINAL[part]
        for b in keys.SIZES:
            row=u["summary"][str(b)]
            prefix=[title if b==4 else "",f"{b}B"]
            lines.append(" & ".join(prefix+[r"Logged"]+list(map(f,row["vllm"]["all"]))+["---"]*5)+r"\\")
            for i in [m]+[e for e in keys.STYLES if e!=m]:
                c=row[str(i)]
                txt=("" if i!=m else r"\emph{")+NAMES[i]+("" if i!=m else "}")
                items=["","",txt]+list(map(f,c["all"]))
                if i==m:
                    items+=["---"]*5
                else:
                    name=f"{b}-move{i}-gap"
                    a=u["source"]["intervals"][name]
                    assert abs(a[0]-c["shift"]["all"][0])<1e-10
                    items+=list(map(f,c["shift"]["all"]))+[ci(a),ci(u["topic"]["intervals"][name])if part=="test"else "---"]
                lines.append(" & ".join(items)+r"\\")
            lines.append(r"\addlinespace")
        lines[-1]=r"\midrule"
    lines[-1]=r"\bottomrule\end{tabular*}"
    lines.extend([r"\caption{Post hoc key substitutions. Logged gives the original vLLM results. Italics indicate the same key scored again with Transformers. Fit, Dev.\ and Test name the inventory of key descriptions substituted into the source split on the left. The first three numbers decompose the difference between ranking rules by reader. The next three decompose the change from the italic row by which reader sees the new wording. Event denotes the account reader. The intervals use paired source or topic resampling.}",
                  r"\label{tab:rendered}\end{table*}"])
    (PAPER/"key-change-table.tex").write_text("\n".join(lines)+"\n")


def figure(doc):
    # All labels are text in the PDF. Panel width is in thousandths of the ACL line.
    import math
    s=[r"\begin{figure*}[t]\centering",
       r"\begin{tikzpicture}[x=.00099\linewidth,y=.001\linewidth,",
       r"every node/.style={text=ink,inner sep=0pt,font=\sffamily\fontsize{8.1}{9.2}\selectfont}]"]
    def label(x,y,txt,extra=""):
        s.append(r"\node["+extra+f"] at ({x:g},{y:g})"+"{"+txt+"};")
    def segment(p,q,style):
        x,y=p
        u,v=q
        s.append(f"\\draw[{style}] ({x:.2f},{y:.2f})--({u:.2f},{v:.2f});")
    def mark(x,y,b):
        if b==4:
            s.append(f"\\fill[sea] ({x:.2f},{y:.2f}) circle[radius=2.35pt];")
        else:
            s.append(f"\\fill[brick] ({x-5:.2f},{y-5:.2f}) rectangle ({x+5:.2f},{y+5:.2f});")
    label(0,382,r"\textbf{Three ways to describe the same indirect key}","anchor=west")
    label(759,382,r"\textbf{Reader}","anchor=west")
    for x,b in [(854,4),(941,8)]:
        mark(x,382,b)
        label(x+15,382,f"{b}B","anchor=west")
    for i,txt in enumerate([
        r"Ticket first, map second. The second item is marked blue and the first red.",
        r"Ticket on the left, map on the right. The right sketch is blue and the left red.",
        r"A star by the ticket, a ring by the map. The ring is blue and the star red."]):
        y=346-29*i
        s.append(r"\fill[ink!5,rounded corners=1pt] (0,"+str(y-12)+") rectangle (998,"+str(y+12)+");")
        label(13,y,r"\textbf{"+["Fit","Dev.","Test"][i]+"}","anchor=west")
        label(119,y,txt,"anchor=west")
    label(0,244,r"\textbf{Set minus turn ranking on the same held-out sources (points)}","anchor=west")
    z=doc["parts"]["test"]["summary"]
    def point(b,i,h):
        return z[str(b)][str(i)]["family"][h][0]
    vals=[point(b,i,h)for b in keys.SIZES for i in keys.STYLES for h in range(4)]
    lo=min(-20,10*math.floor((min(vals)-3)/10))
    hi=max(30,10*math.ceil((max(vals)+3)/10))
    step=10 if hi-lo<=70 else 20
    lo=math.floor(lo/step)*step
    hi=math.ceil(hi/step)*step
    def scale(v):
        return 38+151*(v-lo)/(hi-lo)
    for h,t in enumerate(["Direct","Correction","Indirect","Swap rejected"]):
        left=55+238*h
        label(left+108,213,r"\textbf{"+t+"}")
        if h==2:
            s.append(f"\\fill[pine!5] ({left-5},28) rectangle ({left+221},197);")
        for n in range(lo,hi+1,step):
            y=scale(n)
            segment((left,y),(left+216,y),"ink!65,line width=.55pt"if n==0 else "ink!20,line width=.3pt")
            if not h:label(left-12,y,str(n),"anchor=east")
        for i in keys.STYLES:
            x=left+36+72*i
            label(x,9,NAMES[i])
            x1,x2=x-5,x+5
            y1,y2=[scale(point(b,i,h))for b in keys.SIZES]
            segment((x1,y1),(x2,y2),"ink!42,line width=.85pt")
            mark(x1,y1,4)
            mark(x2,y2,8)
    s.extend([r"\end{tikzpicture}",
              r"\caption{Changing the key while keeping the speaker's account fixed. Examples are abbreviated. For each family, the same 256 held-out sources are evaluated three times per run. Paired marks compare sizes on the same key inventory. Positive values favor set ranking. Points are means over three paired searches with the same backend.}",
              r"\label{fig:key-change}\end{figure*}"])
    (PAPER/"key-change-plot.tex").write_text("\n".join(s)+"\n")


def main(stamp):
    assert re.fullmatch(r"[a-f0-9]{64}",stamp)
    doc=seal.read(fx.TARGET/(stamp+".json"))
    assert checksum(doc)==stamp and doc["design"]==fx.TAG
    assert identity(fx.__file__)==doc["script"]
    for b in keys.SIZES:
        assert checksum(seal.read(fx.raw.ROOT/f"{b}.json"))==doc["inputs"][str(b)]
    table(doc)
    figure(doc)
    print("Rendered",stamp)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stamp")
    main(cli.parse_args().stamp)
