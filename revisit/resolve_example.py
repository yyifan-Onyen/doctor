"""A successful and an unsuccessful second reading. Both are screening cases."""
from pathlib import Path
from . import probe_votes as v, probe_solution as p
from .record import public,grade

ROOT=Path("docs/paper/revisit")
CASES=(613,776)
TERMS=(
  ("Matching a companion", "I first saw cyan alone.", "I saw purple with a friend.",
     "I went back to the one I first saw","when I had company."),
  ("Missing a temporal qualification", "My colleague had arrived when I saw cyan.",
     "I was still waiting when I saw purple.",
     "I went back to the one I first saw","while my colleague had yet to arrive."))
CLUES=("with a friend","I was still waiting")


def audit():
    part="screen"
    rows=v.st.corpus(part)
    base=v.supervised(4,part,"structured")
    add=v.records_read(4,part,"notes")
    old=v.outcome(part,base)[0]
    new=v.outcome(part,p.use_cue(p.cues(part),base.from_pair(add)))[0]
    contrasts=[]
    for j,i in enumerate(CASES):
        t=public(rows[i])
        text=v.f.read(t)
        d=p.lexical.parser.form(t)
        assert CLUES[j] in d.evidence[1]
        assert d.mention==TERMS[j][-2]+" "+TERMS[j][-1]
        assert [text.marks[r] for r in text.marker_order("account")]==["cyan","purple"]
        assert p.cues(part)[i]==0 and add.calls[i]==2
        a,b=float(base.logits[i]),float(add.logits[i])
        assert max(abs(a),abs(a+b))<6.5
        assert grade(rows[i],int(old[i]))["hit"]==int(a<0)==j
        assert grade(rows[i],int(new[i]))["hit"]==int(a+b<0)==1-j
        contrasts.append((a,b))
    return contrasts


def draw():
    lines=[r"""\begin{figure*}[t]
\centering
\begin{tikzpicture}[x=1cm,y=1cm,line cap=round,
 every node/.style={anchor=west,inner sep=0pt,font=\sffamily\footnotesize,text=ink}]
\draw[ink!30] (0,5.67)--(15.9,5.67);
\draw[ink!22] (7.94,0)--(7.94,5.42);"""]
    for j,((a,b),(head,first,second,one,two)) in enumerate(zip(audit(),TERMS,strict=True)):
        start,end=3.78+.457*a,3.78+.457*(a+b)
        chosen=["purple","cyan"][j]
        quality=["correct","error"][j]
        color=["pine","brick"][j]
        parts=(r"\begin{scope}[xshift="+str(8.18*j)+"cm]",
              r"\node[font=\sffamily\small\bfseries] at (0,5.27){"+("A" if not j else "B")+r"\quad "+head+"};",
              r"\node[text=ink!72] at (0,4.64){1};",
              r"\node[text=ink!72] at (0,4.16){2};",
              r"\node at (.45,4.64){"+first+"};",
              r"\node at (.45,4.16){"+second+"};",
              r"\fill[sea!6,rounded corners=1.5pt] (0,2.72) rectangle (7.57,3.77);",
              r"\node at (.22,3.45){``"+one+"};",
              r"\node at (.22,3.02){"+two+"''};",
              r"\node at (0,2.25){Probe $"+f"{a:+.2f}"+r"$\quad Records $"+f"{b:+.2f}"+r"$\quad Sum $"+f"{a+b:+.2f}"+"$};",
              r"\draw[ink!36] (.26,1.34)--(7.30,1.34);",
              r"\draw[ink!56,dashed] (3.78,.99)--(3.78,1.82);",
              r"\node[anchor=center,text=ink!65,font=\sffamily\scriptsize] at (3.78,.77){0};",
              r"\node[anchor=west,text=ink!75] at (0,.80){Second (purple)};",
              r"\node[anchor=east,text=ink!75] at (7.57,.80){First (cyan)};",
              r"\draw[thick,"+color+f"] ({start:.4f},1.34)--({end:.4f},1.34);",
              r"\draw[ink,fill=white,thick] "+f"({start:.4f},1.34) circle[radius=2.15pt];",
              r"\fill["+color+"] "+f"({end:.4f},1.34) circle[radius=2.5pt];",
              r"\node[anchor=center,font=\sffamily\footnotesize\bfseries,text="+color+
               r"] at (3.78,.20){Final choice \ "+chosen+r" \ ("+quality+")};",
              r"\end{scope}")
        lines.extend(parts)
    lines.append(r"""\end{tikzpicture}
\caption{How a second reading changes a decision. Both 4B screening examples concern the second item.
An open circle shows the initial score and a filled circle shows the sum. Negative scores favor the second item.
The second reading can resolve a paraphrase of a social situation (A) or reverse a correct response about timing (B).
We chose these examples to illustrate both directions. The first two lines condense the records.}
\label{fig:resolve}\end{figure*}""")
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    tex=draw()
    (ROOT/"resolve-example.tex").write_text(tex)
    print(len(tex),CASES)
