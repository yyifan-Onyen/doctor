"""Render the decision-list audit after checking each source-level replay."""
import argparse
from statistics import mean

from . import cascade as study, cascade_run as direct, seal
from .engine import checksum, identity
from .search import SEEDS

LABEL={"linked":"Set first","single":"Turn first","unanimous":"All cues","certain":"All orders"}
OUT=direct.ROOT


def line(*v):
    return " & ".join(map(str,v))+r"\\"


def num(x):
    return f"{100*x:.2f}"


def delta(x):
    return "$"+f"{round(100*x,2)+0.:+.2f}"+"$"


def load(part):
    models={}
    folds={}
    plan=study.protocol("read")
    for b in (4,8):
        data=seal.read(study.ROOT/part/f"{b}.json")
        replay=seal.read(OUT/part/f"{b}.json")
        assert replay["raw"]==checksum(data) and replay["code"]==identity(direct.__file__)
        assert data["run"]==plan and data["trial"]==list(SEEDS)
        assert data["b"]==b and data["part"]==part
        for k in study.NAMES:
            for j,t in enumerate(SEEDS):
                x=data["raw"][k][j]
                fit=seal.read(study.filename(b,t))
                assert fit["run"]==plan and fit["records"][k]["accept"]==x["accepted"]
                z=x if x["accepted"] else data["policies"]["reference"][j]
                assert z==data["policies"][k][j]
                assert z["early"]>=z["errors"]
                for h,seq in z["outcomes"].items():
                    assert len(seq)==(1024 if part=="test" else 192)
                    assert z["nums"][h]==mean(seq)
        for mode in direct.MODES:
            for j,t in enumerate(SEEDS):
                block=replay["metrics"][str(t)][mode]
                z=data["policies"][mode][j]
                assert z["actions"]==block["checksum"]
                assert block["scores"]["all16"]==mean(block["all16"])
                assert block["scores"]["joint"]==z["nums"]["joint"]
        models[b]=data
        folds[b]=replay["metrics"]
    return models,folds


def table(part,data):
    out=[
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{1.85pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{6}{c}{4B} & \multicolumn{6}{c}{8B}\\",
        r"\cmidrule(lr){3-8}\cmidrule(lr){9-14}",
        line("Cues","Choice",*(["Pass","Early","Wrong","Four","Full","Calls"]*2)),
        r"\midrule",
    ]
    for prior,label in (("prior","26"),("full","45")):
        for order,title in LABEL.items():
            scores=[]
            k=prior+"-"+order
            for b in data:
                raw=data[b]["raw"][k]
                n=sum(1 for d in raw if d["accepted"])
                final=data[b]["policies"][k]
                def avg(f):
                    return mean(d["nums"][f] for d in final)
                err=sum(z["errors"] for z in final)
                early=sum(z["early"] for z in final)
                scores.extend([n,num(avg("coverage")),num(err/early) if early else "---",
                               num(avg("joint")),num(avg("full")),f"{avg('calls'):.3f}"])
            name=r"\textbf{All orders}" if prior=="full" and order=="certain" else title
            out.append(line(label if order=="linked" else "",name,*scores))
        out.append(r"\addlinespace[2pt]")
    baseline=[]
    for b in data:
        base=data[b]["policies"]["fixed"]
        baseline.extend(["3","0","---",num(mean(z["nums"]["joint"] for z in base)),
                        num(mean(z["nums"]["full"] for z in base)),
                        f"{mean(z['nums']['calls'] for z in base):.3f}"])
    label="Development" if part=="dev" else "Test"
    out.append(line("---","Fixed",*baseline))
    out.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{"+label+r" results after the approval decision for each of three runs. Pass counts approved "
        r"replacements. Early counts turns handled by the cue list, excluding arithmetic. Wrong gives the error "
        r"rate within those early decisions, pooled over runs. Four and Full cover all sources. These four "
        r"columns are percentages. Calls counts mean neural readings of an account per turn, including unchanged "
        r"readers when approval failed. Fixed uses the same local mixture without a list.}",
        r"\label{tab:reach}\end{table*}",
    ])
    return out


def details(part,data,folds):
    rows=[]
    for b,d in data.items():
        k="full-certain"
        delta_joint=d["contrast"][k]["joint"]
        delta_cost=d["contrast"][k]["calls"]
        numbers=d["policies"][k]
        assert all(z["accepted"] for z in numbers)
        wrong=sum(z["errors"] for z in numbers)
        early=sum(z["early"] for z in numbers)
        scores=[mean(x[name]["scores"]["all16"] for x in folds[b].values()) for name in direct.MODES]
        rows.append((b,delta_joint,delta_cost,early,wrong,scores))
        print(part,b,"early/errors",early,wrong,"per group",delta_joint["deltas"],"cost",delta_cost["delta"])
    assert rows[0][3:5]==rows[1][3:5]
    def contrast(fmt,index):
        return " and ".join(fmt(r[index]) for r in rows)
    def interval(v):
        return delta(v["delta"])+" $["+num(v["lo"])+","+num(v["hi"])+"]$"
    def calls(v):
        return f"{-v['delta']:.3f}"+" $["+f"{-v['hi']:.3f},{-v['lo']:.3f}"+"]$"
    numbers=rows[0]
    joint=contrast(interval,1)
    count=contrast(calls,2)
    all16=contrast(lambda v:num(v[0])+r"\% to "+num(v[1])+r"\%",5)
    return [
        r"\paragraph{Accuracy and cost.}",
        "Across the three runs at each size, the longer library returned an order-independent answer "
        f"on {numbers[3]:,} turns and made {numbers[4]:,} errors there. "
        "Relative to the fixed mixture, the change in Four in points was "+joint+
        " for 4B and 8B respectively. Mean neural readings saved per turn were "+count+
        r". Brackets show paired 95\% bootstrap intervals across sources at fixed fits. "
        "A direct implementation that requests scores only when needed reproduced every decision and the mean "
        "call count. Requiring all 16 changes of wording and names took success from "+all16+
        " for the same two sizes, comparing the fixed mixture with the longer library under all orders.",
    ]


def timing(data):
    x=[]
    for b in data:
        z=seal.read(OUT/"timing"/f"{b}.json")
        assert z["study"]==checksum(direct.plan()) and z["size"]==b
        for mode in direct.MODES:
            a=z["summary"][mode]
            assert a["count"]==96
            print(b,mode,a)
            x.append(a)
    how=lambda a:f"{a['mean_ms']:.2f}"
    ms= [how(a)+" to "+how(z) for a,z in zip(x[::2],x[1::2],strict=True)]
    flush=sum(e["flushed"] for e in x)
    return [
        r"\paragraph{Wall time.}",
        "We time one request at a time on 32 development interviews and all three fits. We clear prefix, parsing, "
        f"cue and reachability caches before each request. The engine confirmed {flush}/384 prefix resets. "
        "We exclude resets and the three warm-ups per fit and method. Mean time for the first action changed "
        "from "+ms[0]+" ms at 4B and from "+ms[1]+" ms at 8B. This includes resolving order disagreement.",
    ]


if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    p.add_argument("--timing",action="store_true")
    o=p.parse_args()
    values,audit=load(o.part)
    items=table(o.part,values)+details(o.part,values,audit)
    if o.timing:
        items+=timing(values)
    (Path("docs/paper/revisit")/"prefix-results.tex").write_text("\n".join(items)+"\n")
