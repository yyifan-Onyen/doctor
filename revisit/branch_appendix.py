"""Displays for the one-row and fixed-marginal association experiments.

Re-evaluate the registered analyses rather than transcribing model scores.
Synthetic tests cannot publish either table.
"""
import argparse

import numpy as np

from . import branch_association as association, sharc as data, sole_score as one
from . import sharc_display as tex
from .engine import checksum,identity


def paired(observed,title):
    out=[]
    numerical=[]
    for b in data.SIZES:
        if out:
            out.append(r"\midrule")
        for i,(arm,kind) in enumerate((("linked","Real"),("copied","Borrowed"),("omitted","Blank"),
                                      ("linked-marginal","Real (marg.)"),("copied-marginal","Borrowed (marg.)"))):
            key=f"{b}/{arm}"
            item=observed["systems"][key]
            for part,v in item.items():
                if v is None:
                    continue
                numerical.append(dict(policy=key,part=part,n=v["n"],mean=v["value"],groups=v["groups"],
                                      low=v["bootstrap"]["interval"][0],high=v["bootstrap"]["interval"][1],
                                      **{f"seed{k}":x for k,x in zip(data.TRIALS,v["seed"],strict=True)}))
            show=[tex.value(item[q]["value"] if item[q] else None) for q in ("history","pairs","ask")]
            if arm in one.ALTS and item["ask"]:
                z,=[t for t in observed["contrasts"] if t["other"]==key]
                ask=z["delta"]["ask"]
                ref=observed["systems"][z["ours"]]["ask"]
                assert np.isclose(ref["value"]-item["ask"]["value"],ask["value"])
                assert np.allclose(np.array(ref["seed"])-item["ask"]["seed"],ask["seed"])
                scores=[tex.value(ask["value"]),tex.interval(ask["bootstrap"]["interval"]),tex.prob(z["adjusted"])]
            else:
                scores=[r"\textendash"]*3
            tex.add(out,str(b)+"B" if i==0 else "",kind,*show,*scores)
    n=observed["systems"]["4/linked"]["history"]["n"]
    cap=(
        "ShARC "+title+" with one training row per prefix. Turn covers "+
        f"{n:,}"+r" records with history. Both and Ask use the same pairs as Table~\ref{tab:branches-all}. "
        r"$\Delta$ is real minus control on Ask in percentage points. We give pointwise 95\% source intervals and "
        r"Holm-adjusted $p$-values across four contrasts. Marginal decoding is descriptive."
    )
    header=("Size","Target","Turn","Both","Ask",r"$\Delta$","Interval",r"$p$")
    return tex.table("sole","llrrrrlr",header,out,cap,True),tex.write_csv(numerical)


def invariance(observed,title):
    out=[]
    numerical=[]
    for b in data.SIZES:
        for j,arm in enumerate(association.ARMS):
            if out:
                out.append(r"\midrule")
            key=f"{b}/{arm}"
            for part,view in observed[key].items():
                if view is None:
                    continue
                v={name:z["mean"]for name,z in view["results"].items()}
                for name,rec in view["results"].items():
                    numerical.append(dict(policy=key,part=part,metric=name,n=view["pairs"],groups=view["groups"],
                                          **rec,**{f"seed{t}":q for t,q in zip(data.TRIALS,view["seeds"][name],strict=True)}))
                assert np.isclose(v["strict"],v["wrong_strict"]+v["correct_strict"])
                for other in association.POLICIES[1:]:
                    assert v[other+"_exchange"]+v["strict"]<=1.+1.e-10
                    assert np.isclose(v[other+"_difference"],v["nominal"]-v[other])
                if part not in ("all","ask"):
                    continue
                metrics=("strict","wrong_strict","product_exchange","nominal","product","half","robust")
                tex.add(out,f"{b}B" if part=="all" else "",tex.LABELS[arm] if part=="all" else "",
                        "Both" if part=="all" else "Ask",*[tex.value(v[k]) for k in metrics])
    cap=(
        "Sensitivity to changing the association on ShARC "+title+
        r" pairs (\%). Every rate uses the entire indicated subset, averaged over runs. "
        r"Fixed is the share of unique decisions under every association with the same margins. "
        r"Wrong counts pairs that are both fixed and incorrect. Switch compares the chosen pair of actions with "
        r"the one chosen after imposing independence. The final columns report paired accuracy under nominal utility, "
        r"independence, and minimax regret at $t=\tfrac12$ and $t=1$."
    )
    header=("Size","Reader","Set","Fixed","Wrong","Switch","Nom.","Indep.",r"$1/2$",r"$1$")
    return tex.table("association","lllrrrrrrr",header,out,cap,True),tex.write_csv(numerical)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("dev","test","check"))
    a=parser.parse_args()
    mock=a.part=="check"
    part="dev" if mock else a.part
    label="development" if part=="dev" else "test"
    o=one.score(part,mock)
    z=association.compute(part,mock)
    assert o["dummy"]==mock
    tables={
        "sole":paired(o["analysis"],label),
        "association":invariance(z["summary"],label)
    }
    digest=checksum(dict(tables=tables,one=checksum(o),association=checksum(z),
                         script=identity(__file__),formatter=identity(tex.__file__)))
    for prefix,(tab,csv)in tables.items():
        print("mock" if mock else part,prefix,len(tab),len(csv.splitlines()),digest)
        if mock:
            continue
        target=tex.PUBLIC/part/digest
        target.mkdir(parents=True,exist_ok=True)
        (target/f"{prefix}.csv").write_text(csv)
        (tex.DISPLAY/f"branches-{prefix}-{part}.tex").write_text(tab)


if __name__=="__main__":
    main()

