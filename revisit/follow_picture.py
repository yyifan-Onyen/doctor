"""Paired decision example with exactly shared, integer-valued margins."""
from pathlib import Path
import numpy as np
from . import follow_decode as f

PAPER=Path("docs/paper/revisit")
ALTS=("Yes","No","Ask")


def example():
    a=np.array([40,35,25])
    b=np.array([20,60,20])
    x=np.outer(a,b)//100
    y=np.array([[10,19,11],[4,29,2],[6,12,7]])
    for u in (x,y):
        np.testing.assert_array_equal(u.sum(1),a)
        np.testing.assert_array_equal(u.sum(0),b)
    assert x.argmax()==1 and y.argmax()==4
    p=a[None]/100
    q=b[None]/100
    ok=f.possible(p,q)[0]
    assert ok[0,1] and ok[1,1]
    return a,b,x,y


def draw():
    a,b,x,y=example()
    lines=[r"\begin{figure}[t]\centering",
           r"\begin{tikzpicture}[x=.984cm,y=1cm,every node/.style={inner sep=0pt,font=\sffamily\footnotesize,text=ink}]"]
    def node(x,y,text,extra=""):
        lines.append(fr"\node[{extra}] at ({x:.3f},{y:.3f}) {{{text}}};")
    for s,table,title,color in [(0.,x,"Independent","sea"),(4.03,y,"Same margins","pine")]:
        cx=s+1.86
        node(cx,2.84,title,r"font=\sffamily\small\bfseries")
        lines.append(fr"\draw[ink,line width=.55pt] ({s},2.56)--({s+3.72},2.56);")
        for i,k in enumerate(ALTS):
            xpos=s+1.09+.72*i
            ypos=1.76-.61*i
            node(xpos,2.27,k)
            node(s+.59,ypos,k,"anchor=east")
            node(xpos,-.10,b[i],r"text=ink!78,font=\sffamily\bfseries\footnotesize")
            node(s+3.38,ypos,a[i],r"text=ink!78,font=\sffamily\bfseries\footnotesize")
            for j,num in enumerate(table[i]):
                px=s+1.09+.72*j
                flag=num==table.max()
                fill=color if flag else f"{color}!{round(3+.83*num)}"
                lines.append(fr"\fill[{fill}] ({px-.35:.2f},{ypos-.293:.3f}) rectangle ++(.70,.586);")
                style=r"text=white,font=\sffamily\bfseries\footnotesize" if flag else "text=ink"
                node(px,ypos,num,style)
        lines.append(fr"\draw[ink!65] ({s+.73},.17)--({s+2.97},.17)--({s+2.97},2.05);")
    lines.extend([r"\end{tikzpicture}",
                  r"\caption{Two possible readings of one clarification, in percent. Rows give the action after a positive reply, columns after a negative reply. Totals agree exactly. The most probable action pair (dark cell) switches from (Yes, No) to (No, No). Constructed example.}",
                  r"\label{fig:preserved}\end{figure}"])
    (PAPER/"same-margins.tex").write_text("\n".join(lines)+"\n")


if __name__=="__main__":draw()
