"""Types versus static subword similarity. Always show the gate and both losses."""
import argparse
from pathlib import Path
from statistics import mean

from . import span_study as study

NAMES = {"standard":"Original", "types":"Add types", "vectors":"Add vectors", "lookup":"Omit model votes"}
PAPER=Path("docs/paper/revisit")


def summarize(part,b):
    record=study.seal.read(study.ROOT/part/f"{b}.json")
    assert record["registered"]==study.registered()
    assert record["size"]==b and record["split"]==part
    results={}
    for method,entries in record["methods"].items():
        assert [x["seed"] for x in entries]==list(study.SEEDS)
        def score(k):
            return mean(record["table"][x[k]["actions"]]["scores"]["joint"] for x in entries)
        results[method]=[str(sum(x["accepted"] for x in entries)),f'{100*score("raw"):.2f}',
                         f'{100*score("approved"):.2f}',f'{mean(x["approved"]["calls"] for x in entries):.2f}']
    for comparator in ("standard-joint","types-joint","lookup-joint"):
        v=record["contrasts"][comparator]["joint"]
        print(part,b,comparator,*(round(100*v[k],3) for k in ("delta","lo","hi")))
    return results


def export(part):
    scores=[summarize(part,b) for b in study.SIZES]
    body=[]
    for arm,display in NAMES.items():
        if body:
            body.append(r"\addlinespace[2pt]")
        for kind in study.GOALS:
            values=[display if kind=="individual" else "", "Turn" if kind=="individual" else "Set"]
            for x in scores:
                values.extend(x[arm+"-"+kind])
            body.append(" & ".join(values)+r"\\")
    split="Development" if part=="dev" else "Held-out"
    text=r"""\begin{table*}[t]\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule
&& \multicolumn{4}{c}{4B}&\multicolumn{4}{c}{8B}\\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Candidate & Loss & Pass & Raw & Final & Calls & Pass & Raw & Final & Calls\\\midrule
"""+"\n".join(body)+r"""
\bottomrule\end{tabular*}
\caption{"""+split+r""" comparison of word similarity in the account reader. Pass counts approved candidates out of three. Raw and Final are four-correct percentages before and after the gate. Calls gives the mean number of account prompts needed for the final decision. Even a candidate that omits model votes can revert to a policy that uses them.}
\label{tab:span-geometry}\end{table*}
"""
    (PAPER/"span-geometry.tex").write_text(text)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part",choices=("dev","test"))
    export(ap.parse_args().part)
