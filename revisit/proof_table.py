"""Report proposal costs and the quality of the advice used in certification."""
import argparse
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from statistics import mean

from .proof_study import ROOT, signature, unique
from .verify_edits import BASIS
from .engine import checksum
from .plots import PAPER
from .seal import read

TITLES=dict(turn="Separate",wording="Opposite",source="Both")
COLUMNS=("ordered","priority","script","reader","minimum")


def number(v):
    return str(Decimal(str(v)).quantize(Decimal(".1"),rounding=ROUND_HALF_UP))


def report(part,sizes,scope="short"):
    assert signature()==read(ROOT/"plan.json")
    name="confirmation" if part=="confirm" else "evaluation"
    label="certify" if part=="confirm" else "certify-test"
    caption=("Each row averages 24 logged proposals over 192 sources. Some recur across seeds."
             if part=="confirm" else
             "Each row averages all distinct edits in that model's confirmation runs, each evaluated on "
             "five disjoint samples of 204 or 205 sources. The panels cover all 1,024 evaluation sources.")
    fields=[r"\begin{table*}[t]\centering\small",
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
            r"& & & & \multicolumn{2}{c}{Without a guess} & \multicolumn{2}{c}{With a guess} & & \\",
            r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
            r"Size & Relations & Gates & Available & Order & Width & Rules & Reader & Minimum & Wins\\\midrule"]
    for i,b in enumerate(sizes):
        doc=read(ROOT/part/f"{b}.json")
        assert doc["plan"]==checksum(signature())
        data=doc["data"]
        if part=="test":
            assert len(data)==5*len(unique(b))
        if i:
            fields.append(r"\midrule")
        for j,(arm,width) in enumerate(BASIS.items()):
            pool=[v["counts"][arm]["counts"] for v in data]
            avg={key:mean(z[key] for z in pool) for key in pool[0]}
            win=sum(z["script"]<z["priority"] for z in pool)
            ties=sum(z["script"]==z["priority"] for z in pool)
            successes=sum(x["counts"][arm]["accepted"] for x in data)
            unique_jobs=len({(x["panel"],x["pair"]) for x in data})
            print(part,b,arm,"approved",successes,"votes",len(data),"jobs",unique_jobs,"wins",win,"ties",ties,
                  "script over width",round(avg["script"]/avg["priority"],4),flush=True)
            if arm=="wording":
                for p in ["script","reader","inverted"]:
                    nerror=sum(x["counts"][arm]["wrong"][p] for x in data)
                    total=width*sum(x["n"] for x in data)
                    print("  ",p,"wrong",number(nerror/total*100),"queries",number(avg[p]),
                          "mixed",number(avg[p+"-mix"]),"optimal",sum(z[p]==z["minimum"] for z in pool))
                panel=defaultdict(list)
                for d,z in zip(data,pool,strict=True):
                    panel[d["panel"]].append(z["script"]-z["priority"])
                print("  difference on panels",{k:number(mean(v)) for k,v in sorted(panel.items())})
            left=[str(b)+"B" if j==0 else "",TITLES[arm],str(len(data)),f"{width*mean(r['n'] for r in data):g}"]
            tail=[number(avg[k]) for k in COLUMNS]+[f"{win}/{len(data)}"]
            fields.append(" & ".join(left+tail)+r"\\")
    fields.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{Binary queries to decide on an edit on the "+name+r" panels. "+caption+
        r" Separate allows independent answers to each input. Opposite links the two accounts for a given wording. "
        r"Both also links restatements. Available counts unknown bits per panel. Order follows a text digest. "
        r"Width prioritizes the expected reduction in the range of a gate statistic. Rules and Reader plan using "
        r"unverified guesses. Minimum is the cost of the smallest sufficient set in hindsight. Wins count proposals "
        r"for which Rules used fewer queries than Width. Every decision agrees with the full check.}",
        r"\label{tab:"+label+r"}\end{table*}"])
    if scope=="short":
        assert list(sizes)==[4,8]
        (PAPER/(label+".tex")).write_text("\n".join(fields)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=("confirm","test"))
    cli.add_argument("b",nargs="*",type=int)
    a=cli.parse_args()
    report(a.part,a.b or (4,8),"partial" if a.b else "short")
