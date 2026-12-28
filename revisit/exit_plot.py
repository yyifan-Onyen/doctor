"""Accuracy and cost of the fitted decision rules. All bars use actual counts."""
import argparse
from pathlib import Path
from statistics import mean
import math

from .efficient import ROOT,stored

PAPER=Path("docs/paper/revisit")
METHODS=(("anchor","Fixed reader"),("existing-joint","Earlier cues"),
         ("both-individual","All cues, turn"),("both-joint","All cues, set"))


def points(part,b):
    doc=stored(ROOT/part/f"{b}.json")
    rows=[]
    for k,n in METHODS:
        z=[doc["origin"]]*3 if k=="anchor" else doc["results"][k]["approved"]
        scores=[d["means"]["joint"]*100 for d in z]
        total=len(z[0]["groups"])*4*3
        hits=[sum(d["requests"].get(str(j),0) for d in z) for j in range(4)]
        cost=mean(d["calls"] for d in z)
        assert sum(hits)==total and abs(sum(i*x for i,x in enumerate(hits))/total-cost)<1e-9
        rows.append(dict(name=n,values=scores,requested=[x/total for x in hits],cost=cost,
                         full=100*mean(d["means"]["full"] for d in z),
                         risk=100*mean(d["means"]["unsupported"] for d in z)))
    return rows


def figure(part):
    datasets={b:points(part,b) for b in (4,8)}
    lo=min(min(d["values"]) for rows in datasets.values() for d in rows)
    gap=5 if lo>=82 else 10
    mn=math.floor((lo-1)/gap)*gap
    def x(v):
        return 3.46+3.9*(v-mn)/(100-mn)
    out=[r"\begin{figure*}[t]",r"\centering",
         r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink]",
         r"\definecolor{steel}{HTML}{496475}",r"\definecolor{smoke}{HTML}{E5ECF0}",
         r"\definecolor{mint}{HTML}{197969}",r"\definecolor{pale}{HTML}{B2DBD3}",
         r"\definecolor{midblue}{HTML}{5A85AD}",r"\definecolor{deepblue}{HTML}{294867}"]
    a=out.append
    def node(z,y,msg,style=""):
        a(r"\node[inner sep=0pt,"+style+f"] at ({z:.4f},{y:.4f})"+"{"+msg+"};")
    def rect(l,r,y,color,h=.116):
        if r<=l:return
        a(r"\fill["+color+f"] ({l:.4f},{y-h:.4f}) rectangle ({r:.4f},{y+h:.4f});")
    node(.04,.3,r"\textbf{Procedure}", "anchor=west")
    node(3.28,.3,r"\textbf{A}\ \ All four correct (\%)","anchor=west")
    node(8.82,.3,r"\textbf{B}\ \ Model readings per decision","anchor=west")
    node(15.68,.3,r"\textbf{Mean}","anchor=east")
    for tick in range(mn,101,gap):
        u=x(tick)
        node(u,-.2,str(tick),"text=steel")
        a(r"\draw[smoke,line width=.65pt] "+f"({u:.4f},-.48)--({u:.4f},-4.84);")
    tones=["pale","mint","midblue","deepblue"]
    for k,t in enumerate(tones):
        l=8.82+k*1.31
        rect(l,l+.24,-.2,t,.102)
        node(l+.36,-.2,[r"0",r"1",r"2",r"3"][k],"anchor=west,text=steel")
    a(r"\draw[smoke,line width=.65pt] (.04,-2.67)--(15.7,-2.67);")
    for q,(b,rows) in enumerate(datasets.items()):
        base=-.76-2.3*q
        node(.04,base,rf"\textbf{{{b}B}}","anchor=west")
        for j,r in enumerate(rows):
            y=base-.505*j
            v=mean(r["values"])
            tone="steel" if j==0 else ("pine" if j==3 else "sea")
            label=r["name"]
            node(.77,y,label,"anchor=west")
            low,hi=map(x,[min(r["values"]),max(r["values"])])
            a(r"\draw["+tone+f",line width=1pt] ({low:.4f},{y:.4f})--({hi:.4f},{y:.4f});")
            for xx in (low,hi):
                a(r"\draw["+tone+f",line width=.85pt] ({xx:.4f},{y-.081:.4f})--({xx:.4f},{y+.081:.4f});")
            if j==0:rect(x(v)-.069,x(v)+.069,y,tone,.069)
            elif j==3:
                a(r"\draw[fill=white,pine,line width=1.1pt] "+f"({x(v):.4f},{y:.4f}) circle[radius=.081];")
            else:
                a(r"\fill["+tone+f"] ({x(v):.4f},{y:.4f}) circle[radius=.071];")
            node(8.34,y,f"{v:.1f}","anchor=east,text="+tone)
            start=8.82
            for u,t in zip(r["requested"],tones,strict=True):
                rect(start,start+5.32*u,y,t,.158)
                if u>.16:
                    node(start+5.32*u/2,y,f"{100*u:.0f}"+r"\%","text="+("ink" if t=="pale" else "white"))
                start+=5.32*u
            node(15.64,y,f"{r['cost']:.2f}","anchor=east")
    a(r"\end{tikzpicture}")
    split="development" if part=="dev" else "held-out"
    a(r"\caption{Accuracy and computation on "+split+r" interviews. \textbf{A} Points give the mean over three seeds after the approval check. Horizontal lines give the range, with a square marking the fixed reference. \textbf{B} Each bar divides decisions by how many frozen readings suffice. Numbers inside wide segments are percentages of all decisions. The right column is the mean count. We count only calls for the first decision. All rows use the same key parser and arithmetic.}")
    a(r"\label{fig:exit}")
    a(r"\end{figure*}")
    return "\n".join(out)+"\n"


def table(part):
    out=[r"\begin{table}[t]", r"\centering\small",r"\setlength{\tabcolsep}{2pt}",
         r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrr@{}}",
         r"\toprule",r"Size & Evidence & Four & Full & Unsp.\\",r"\midrule"]
    for b in (4,8):
        if b==8:out.append(r"\addlinespace[3pt]")
        for j,r in enumerate(points(part,b)):
            out.append((str(b)+"B" if j==0 else "")+" & "+r["name"]+
                       " & {:.2f} & {:.2f} & {:.2f}".format(mean(r["values"]),r["full"],r["risk"])+r"\\")
    out.extend([r"\bottomrule",r"\end{tabular*}",
                r"\caption{Set accuracy (Four), complete interviews with the common closing reader (Full), and unsupported decisions per turn (Unsp.). All entries are percentages.}",
                r"\label{tab:exit}",r"\end{table}"])
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    part=p.parse_args().part
    (PAPER/"reader-cost.tex").write_text(figure(part))
    (PAPER/"reader-table.tex").write_text(table(part))
