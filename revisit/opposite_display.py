"""Exposure to shared reference changes for the observed effects, post hoc."""

from pathlib import Path
import numpy as np

from . import opposite_signs as signed, lineage, seal, measure
from .engine import checksum

ID="c81913f97765296d9f34c0b7f97f8e8e2ba9b40ae83b552c76fa1aafc4ee8eb5"


def main():
    info=seal.read(signed.ROOT/(ID+".json"))
    assert checksum(info)==ID
    labels=seal.read(lineage.HERE/"test.json")
    groups=seal.read(signed.ref.ROOT/"test-effects.json")
    assert [x["source"]for x in labels]==[x["source"]for x in groups]
    g=np.array([z["scores"][0]["gain"]for z in groups])
    t=g[:,0]-g[:,1]
    gap=measure.inference(t/3.)
    topic=lineage.resample(t/3.,[x["topic"] for x in labels])
    assert int(t.sum())==sum(info["goal"])==868
    assert abs(gap["delta"]-topic["delta"])<1e-11
    s=[r"\begin{table}[t]\centering\small",
       r"\setlength{\tabcolsep}{2.8pt}",
       r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrr@{}}\toprule",
       r"Allowed changes & 4B & 8B & Both & Diff.\\\midrule"]
    trials=[("erase","Erase the observed sign"),("verify","Guarantee the observed sign")]
    for j,(effect,title) in enumerate(trials):
        if j:s.append(r"\midrule")
        s.append(r"\multicolumn{5}{@{}l}{\emph{"+title+r"}}\\")
        for kind,name in [("withhold","Omit source"),("source","Both wordings"),("wording","Either or both")]:
            if j and kind=="withhold":continue
            row=info["changes"][kind][effect]
            s.append(" & ".join([name]+[str(row[k]) for k in signed.TAGS])+r"\\")
    s.extend([
       r"\bottomrule\end{tabular*}",
       r"\caption{Post hoc analysis of opposite directions. The units are numbers of sources. "
       r"Both uses one subset to address both signs. Diff.\ concerns only the 4B effect minus the 8B effect. "
       r"Guarantees presume that verification finds every selected label correct.}",
       r"\label{tab:signed}\end{table}"])
    lab=info["changes"]["wording"]["quality"]["5"]
    pct=lambda x:f"{100*x:.2f}"
    low,high=[pct(x/info["unit"])for x in lab["bounds"]["interaction"]]
    a,b=[pct(lab["bounds"][str(j)][0]/info["unit"])for j in [4,8]]
    s+=[r"\paragraph{Does the reversal survive?}",
        f"The observed gaps are $+{info['goal'][0]}$ and $-{info['goal'][1]}$ out of {info['unit']:,} decisions on complete sets. "
        f"Their difference is {pct(gap['delta'])} points. Resampling sources together across sizes gives a descriptive "
        rf"95\% interval of $[{pct(gap['lo'])},{pct(gap['hi'])}]$. Resampling {topic['n_clusters']} topics instead gives "
        f"$[{pct(topic['lower'])},{pct(topic['upper'])}]$. This compares fitted systems and cannot identify a causal effect of parameter count.",
        r"",
        r"We repeat the calculation with the 8B sign reversed, so positive now means that turn ranking wins at 8B "
        r"(Table~\ref{tab:signed}). For the difference between gaps, a single reinterpretation must apply to both "
        r"sizes before taking the worst change. If at most "+str(lab["k"])+r" sources are disputed, even the more permissive rule "
        f"leaves at least {a} points favoring links at 4B and {b} points favoring turns at 8B. "
        f"The difference remains between {low} and {high} points. "
        r"A second calculation groups identical sets of possible changes and solves for integer counts, constraining "
        r"their sum within each group by the number of sources. The two answers agree for every entry."]
    Path("docs/paper/revisit/opposite.tex").write_text("\n".join(s)+"\n")
    print(topic["n_clusters"],gap["delta"],a,b,low,high)


if __name__=="__main__":main()
