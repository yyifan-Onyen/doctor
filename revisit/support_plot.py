"""Cumulative positive coverage and reward variation in the training data."""
from statistics import mean

from .action_support import METHODS, POINTS, ROOT, SEEDS, read_json
from .plots import PAPER

FIELDS = ("turn","world","source","mixed")
SCALE=(75,60,25,40)
TITLES=("One input","Both accounts","All four inputs","Reward varies")


def series(b,method,arm="menu"):
    trials=[read_json(ROOT/f"{arm}-{method}-{b}-{t}.json") for t in SEEDS]
    assert all(tuple(c["updates"] for c in r["checkpoints"])==POINTS for r in trials)
    def one(row):
        c=row["coverage"]
        switch=(320-c["absent"]-c["one_world"])/320
        assert c["all_four"]/320 <= switch <= min(1.,row["positive"]/640)
        return dict(turn=row["positive"]/1280,world=switch,source=c["all_four"]/320,
                    mixed=row["mixed"]/(row["updates"]*32))
    d={}
    for i,step in enumerate(POINTS):
        entries=[one(r["checkpoints"][i]) for r in trials]
        d[step]={k:100*mean(v[k] for v in entries) for k in FIELDS}
    return d


def figure():
    lines=[r"\begin{figure*}[t]\centering",
           r"\begin{tikzpicture}[x=1cm,y=1cm,font=\sffamily\footnotesize,text=ink]"]
    add=lines.append
    def xy(x,y):
        return f"({x:.4f},{y:.4f})"
    def note(x,y,txt,opts=""):
        add(r"\node[inner sep=0pt,"+opts+"] at "+xy(x,y)+"{"+txt+"};")
    def draw(x,y,a,b,style):
        add(r"\draw["+style+"] "+xy(x,y)+"--"+xy(a,b)+";")
    def symbol(x,y,which):
        if which=="sft":
            add(r"\draw[sea,fill=white,line width=.7pt] "+xy(x-.052,y-.052)+" rectangle "+xy(x+.052,y+.052)+";")
        else:
            add(r"\fill[brick] "+xy(x,y)+" circle[radius=.058];")
    styles={"sft":"sea,line width=.77pt","grpo":"brick,densely dashed,line width=.77pt"}
    bold=r"font=\sffamily\footnotesize\bfseries"
    tiny=r"font=\sffamily\scriptsize"
    note(0,5.89,"Menu training",bold+",anchor=west")
    for j,kind in enumerate(METHODS):
        x=6.08+4.83*j
        draw(x,5.89,x+.64,5.89,styles[kind])
        symbol(x+.32,5.89,kind)
        note(x+.82,5.89,("Frozen draws for SFT","Online draws for GRPO")[j],"anchor=west")
    for k,b in enumerate((4,8)):
        out={m:series(b,m) for m in METHODS}
        print(b,{m:{q:round(v,1) for q,v in a[128].items()} for m,a in out.items()})
        y0=2.82-2.60*k
        height=1.88
        note(.04,y0+height/2,f"{b}B",bold+",anchor=west")
        for j,(field,title,mx) in enumerate(zip(FIELDS,TITLES,SCALE,strict=True)):
            x0=1.47+3.78*j
            width=2.47
            def x(z):
                return x0+width*z/128.
            def y(v):
                return y0+height*v/mx
            if k==0:
                note(x0+width/2,y0+height+.44,title,bold)
            for val in (0,mx/2,mx):
                draw(x0,y(val),x(128),y(val),"ink!38,line width=.38pt" if val==0 else "ink!18,line width=.34pt")
                note(x0-.08,y(val),f"{val:g}",tiny+",anchor=east")
            for n in (0,32,64,96,128):
                draw(x(n),y0,x(n),y0-.055,"ink!60,line width=.38pt")
                if k:
                    note(x(n),y0-.23,str(n),tiny)
            labels={m:y(out[m][128][field]) for m in METHODS}
            above,below=sorted(labels,key=labels.get,reverse=True)
            if labels[above]-labels[below]<.36:
                mid=.5*(labels[above]+labels[below])
                labels[above],labels[below]=mid+.18,mid-.18
            for m in METHODS:
                points=[(x(n),y(out[m][n][field])) for n in POINTS]
                add(r"\draw["+styles[m]+"] "+"--".join(xy(*p) for p in points)+";")
                for a,v in points:
                    symbol(a,v,m)
                fg="sea" if m=="sft" else "brick"
                note(x(128)+.105,labels[m],f"{out[m][128][field]:.1f}",tiny+",anchor=west,text="+fg)
    note(8.24,-.44,"Cumulative batches of 256 scored actions",r"font=\sffamily\footnotesize")
    add(r"\end{tikzpicture}")
    add(r"\caption{What the fitting run observes. From left to right, the percentage of inputs with a correct sample, "
        r"the percentage of sources with a correct sample in each evidence state under either wording, the percentage "
        r"with a correct sample on all four inputs, and the percentage of eight-draw groups with both successes and "
        r"failures. Curves average three seeds. Vertical scales differ by column. Only the online policy changes "
        r"during collection. Values at right use all 32,768 rewards.}")
    add(r"\label{fig:collection}\end{figure*}")
    (PAPER/"collection.tex").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    figure()
