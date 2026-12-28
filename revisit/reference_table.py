"""A two-size turning-point table with a single denominator."""
import argparse
from pathlib import Path
from . import interpretations as it, seal
from .engine import checksum

DOC = Path("docs/paper/revisit")
MODES = {"withhold":"Omit source","source":"Both wordings","wording":"Either or both"}
COLUMNS = ("4","8","both")


def build(part,restrict):
    if part=="test":
        assert all(seal.finished(b) for b in it.SIZES)
    assert seal.read(it.PLAN)==it.definition()
    d = seal.read(it.ROOT/(part+".json"))
    caption = "Development" if part=="dev" else "Evaluation"
    assert d["plan"]==checksum(it.definition())
    def cells(stat,limit):
        assert all(0<=v<=limit for v in stat.values() if v is not None)
        return " & ".join(str(stat[q]) if stat[q] is not None else r"$\infty$" for q in COLUMNS)
    lines = [r"\begin{table}[t]\centering\small",
             r"\setlength{\tabcolsep}{2.7pt}",
             r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule",
             r"Allowed changes & 4B & 8B & Both\\\midrule"]
    for role,heading in [("erase","Make the gain nonpositive"),("confirm","Certify a positive gain")]:
        lines.append(r"\multicolumn{4}{@{}l}{\emph{"+heading+r"}}\\")
        for variant,title in MODES.items():
            obj=d["change"][variant]
            if role not in obj:
                continue
            if role=="confirm":
                proof=seal.read(it.ROOT/f"confirm-{variant}-{part}.json")
                assert proof["audit"]==checksum(d) and proof["count"]==obj["confirm"]["both"]
                assert proof["count"] is None or min(proof["worst"])>0
            lines.append(title + " & " + cells(obj[role],d["n"])+r"\\")
        lines.append(r"\midrule")
    if restrict:
        aux=seal.read(it.ROOT/(part+"-restricted.json"))
        assert aux["effects"]==d["effects"]
        lines.append(r"\multicolumn{4}{@{}l}{\emph{Make nonpositive on disputed cases only}}\\")
        for variant,title in MODES.items():
            lines.append(title+" & "+cells(aux["change"][variant]["erase"],aux["eligibility"])+r"\\")
        lines.append(r"\midrule")
    lines[-1]=r"\bottomrule\end{tabular*}"
    foot=(" The last block permits changes only on the "+str(aux["eligibility"])+
          " sources for which the two model readers did not both identify every referent.") if restrict else ""
    lines.extend([r"\caption{"+caption+" comparison of linked and turn search on "+f"{d['n']:,}"+
                   r" sources. The upper block minimizes the number of sources to change. The next minimizes the number whose original labels we would have to verify. Both uses a common subset. Zero changes means the gap was already nonpositive. An impossible condition is marked $\infty$."+foot+"}",
                  r"\label{tab:reference-set}\end{table}"])
    (DOC/"reference-counts.tex").write_text("\n".join(lines)+"\n")
    print(part,restrict,d["n"],d["gain"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["dev","test"])
    p.add_argument("--panel",action="store_true")
    args=p.parse_args()
    build(args.split,args.panel)
