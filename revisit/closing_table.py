"""Separate conditional closing accuracy from the complete six-reply test."""
import argparse
from pathlib import Path
from statistics import mean

from . import closing, exit_checks, seal, efficient

DOC=Path("docs/paper/revisit")
METHODS=(("menu","All options"),("stop","Only summaries"),("object","Only this item"),
         ("local","Short question"),("reverse","Reversed order"),("average","Average"),("syntax","Known syntax"))


def values(part,b):
    if part=="test":
        seal.finished(b)
    c=seal.read(closing.FOLDER/part/f"{b}.json")
    d=seal.read(exit_checks.ROOT/"post"/part/f"{b}.json")
    assert c["replication"]==d["replication"]
    n=c["replication"]["turns"]
    rows={}
    for m,_ in METHODS:
        score=c["report"][m]["conditional"]
        components=[d["results"][f"both-joint-{t}"]["composed"][m] for t in efficient.SEEDS]
        total=components[0]["n"]
        ask=components[0]["n_asked"]
        assert all((r["n"],r["n_asked"])==(total,ask) for r in components)
        rows[m]=[score["all_six"]]+[mean(r[q][k] for r in components) for q,k in
                                    (("avg","original"),("avg","six"),("asked","six"))]
        assert all(abs(r["avg"]["six"]*total-round(r["avg"]["six"]*total))<1.e-8 for r in components)
        assert abs(score["all_six"]*n-round(score["all_six"]*n))<1.e-8
    return rows,(n,total,ask),c["replication"]


def table(part):
    label="Development" if part=="dev" else "Held-out"
    lines=[r"\begin{table}[t]\centering\small",r"\setlength{\tabcolsep}{2pt}",
           r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}",r"\toprule",
           r"& & Given & \multicolumn{3}{c}{Complete sources}\\",
           r"\cmidrule(l){4-6}",r"& Closing rule & Ask & One & Six & Need\\",r"\midrule"]
    for b in (4,8):
        rows,counts,duplicate=values(part,b)
        if b==4:
            n,groups,ask=counts
        else:
            assert (n,groups,ask)==counts
            lines.append(r"\addlinespace")
        for j,(m,name) in enumerate(METHODS):
            lines.append(" & ".join([f"{b}B" if not j else "",name,*[f"{100*x:.1f}" for x in rows[m]]])+r"\\")
        print(part,b,counts,duplicate,rows["average"])
    lines.extend([r"\bottomrule",r"\end{tabular*}",
        r"\caption{"+label+r" completion (\%). Given the right question, all six replies must be handled correctly at each of "+
        f"{n:,} turns. For the {groups:,} sources, One uses the original explicit answer and Six requires every reply. "+
        f"Need restricts Six to the {ask:,} sources requiring a question. "+
        r"The complete columns average three runs of the combined reader.}",r"\label{tab:closing}",r"\end{table}"])
    (DOC/"closing-table.tex").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("dev","test"))
    table(parser.parse_args().part)
