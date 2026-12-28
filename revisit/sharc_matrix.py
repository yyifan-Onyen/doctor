"""Show the observed training code frequencies, including missing outcomes."""
from pathlib import Path

from . import sharc as d, sharc_information as audit, sharc_plan as plan
from .engine import checksum,identity
from .seal import read

PAPER=Path("docs/paper/revisit")
TICKET="02ad409f86d0caa932f4a8ec99b6dd37f82109051396762fb09ea73ca32cda7f"


def render():
    obj=read(d.ROOT/"training-check"/TICKET/"facts.json")
    assert checksum(obj)==TICKET
    assert obj["registry"]==plan.check() and obj["code"]==identity(audit.__file__)
    counts=obj["observed"]["coupled-27"]["counts"]
    assert sum(map(sum,counts))==15006
    marked={(2,1),(2,4),(4,1)}
    assert sum(counts[i][j] for i,j in marked)==738+795+2151
    tex=[r"\begin{figure*}[t]\centering",
         r"\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,every node/.style={text=ink,inner sep=0pt,font=\sffamily\footnotesize}]"]

    def label(x,y,text,align="west",color="ink",style=""):
        tex.append(rf"\node[anchor={align},text={color}{style}] at ({x:.3f},{y:.3f})"+"{"+text+"};")

    def rule(x,y,u,v,style):
        tex.append(rf"\draw[{style}] ({x:.3f},{y:.3f})--({u:.3f},{v:.3f});")

    bold=r",font=\sffamily\bfseries\small"
    medium=r",font=\sffamily\bfseries\footnotesize"
    rule(0,5.68,7.53,5.68,"ink")
    rule(7.89,5.68,15.92,5.68,"ink")
    label(0,5.98,r"A\quad One prefix, two possible replies",style=bold)
    label(7.89,5.98,r"B\quad Training codes compatible with (Ask, No)",style=bold)
    label(0,5.31,"Rule",style=medium)
    label(1.68,5.31,"A locker requires membership and")
    label(1.68,4.85,"a paid deposit.")
    label(0,4.24,"Request",style=medium)
    label(1.68,4.24,"Can I rent a locker?")
    label(0,3.62,"Follow-up",style=medium)
    label(1.68,3.62,"Are you a member?")
    rule(3.06,3.35,3.06,3,"ink!62")
    rule(.68,3,5.37,3,"ink!62")
    for x,v in ((.68,"Yes"),(5.37,"No")):
        rule(x,3,x,2.68,"ink!62,->")
        label(x,2.49,v,"center",style=medium)
        rule(x,2.27,x,1.9,"ink!62,->")
    label(0,1.60,"Ask",color="sea",style=bold)
    label(0,1.06,"Have you paid a deposit?")
    label(4.92,1.60,"No",color="brick",style=bold)
    label(4.92,1.06,"End the dialogue.")
    rule(0,.70,7.53,.70,"ink!23")
    label(0,.29,"Predicted table")
    label(2.61,.29,r"(\textcolor{sea}{Ask}, \textcolor{brick}{No})",style=medium)
    label(4.74,.29,"Code R")
    labels=["Yes","No","Ask","Irrel.",r"$\bot$"]
    center=13.045
    label(center,5.26,"Decision after a negative reply","center",style=medium)
    label(8.20,2.60,"Decision after a positive reply","center",style=r",rotate=90,font=\sffamily\bfseries\footnotesize")
    for j,t in enumerate(labels):
        x=10.67+j*1.16
        label(x,4.70,t,"center","brick" if j==1 else "ink",medium if j==1 else "")
    for i,row in enumerate(counts):
        y=4.07-.734*i
        label(9.79,y,labels[i],"east","sea" if i==2 else "ink",medium if i==2 else "")
        for j,n in enumerate(row):
            x=10.67+1.16*j
            if i==j==4:
                rule(x-.39,y-.208,x+.39,y+.208,"ink!38,thin")
                continue
            main=(i,j)==(2,1)
            selected=(i,j) in marked
            style="fill=pine" if main else "fill=pine!10,draw=pine,line width=.55pt" if selected else "fill=ink!4"
            tex.append(rf"\path[{style}] ({x-.552:.3f},{y-.326:.3f}) rectangle ++(1.104,.652);")
            arg="white" if main else "pine!85!black" if selected else "ink" if n else "ink!50"
            label(x,y,f"{n:,}","center",arg,medium if selected else "")
    tex.extend([r"\fill[pine] (8.71,.16) rectangle (8.99,.41);"])
    label(9.14,.29,"Both decisions")
    tex.append(r"\path[fill=pine!10,draw=pine,line width=.55pt] (12.04,.16) rectangle (12.32,.41);")
    label(12.47,.29,"One recorded decision")
    tex.append(r"""\end{tikzpicture}
\caption{Training a decision table on ShARC.
(A) An invented example. We predict one table, then use the actual reply to select its cell.
(B) Counts for the 15,006 training rows with a history. Each matrix entry is one possible token target.
A missing decision ($\bot$) differs from an irrelevant rule (Irrel.). The three highlighted tokens agree
with the example wherever an outcome is recorded. Their \emph{predicted probabilities} are added
at inference. Counts include repeats and do not enter this sum.}
\label{fig:decision-table}\end{figure*}""")
    (PAPER/"sharc-matrix.tex").write_text("\n".join(tex)+"\n")


if __name__=="__main__":
    render()
