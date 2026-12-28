"""Print the fixed single-reader, calibrated and wording comparisons together.

For bootstrapping or model selection use the registered analysis modules.
This module checks the joins and produces an archive for the appendix.
No calibration, fitting or inference runs in the publication path.
"""
import argparse
import csv
import io
from pathlib import Path

import numpy as np

from . import ask_metrics as ask, ask_plan, sharc as d, sharc_calibration as cal
from . import sharc_results as one, sharc_stats as stats
from .engine import checksum, identity
from .seal import read

DISPLAY=Path(__file__).resolve().parents[1]/"docs"/"paper"/"revisit"
PUBLIC=d.ROOT/"display"
BASIC=("base","checklist","direct","separate","shuffled","coupled")
EXTRA=("direct","independent","pseudo","related","all")
PHRASE=("frozen","no-rule","blank","reversed","write")
LABELS={
    "base":"Frozen","checklist":"Checklist","direct":"Direct","separate":"Separate",
    "shuffled":"Shuffled","coupled":"Coupled","latest":"Last reply","pattern":"Pattern",
    "dialogue":"Dialogue","lexical":"With rule","related":"D+S+C","pseudo":"D+S+P",
    "independent":"D+S","all":"D+S+C+P","frozen":"Frozen","write":"Fitted",
    "no-rule":"No rule","blank":"Blank","reversed":"Reversed"
}


def value(x,places=1,signed=False):
    if x is None:
        return r"\textendash"
    assert np.isfinite(x)
    num=100*x
    if abs(num)<.5*10.**(-places):
        num=0.
    s=format(num,("+" if signed else "")+f".{places}f")
    return "$"+s+"$"


def interval(bounds):
    if bounds is None:
        return r"\textendash"
    return "$["+",".join(f"{100*q:.1f}" for q in bounds)+"]$"


def prob(x):
    assert 0<=x<=1
    if x<.001:
        return "$<.001$"
    return "$"+f"{x:.3f}".lstrip("0")+"$"


def add(out,*cols):
    out.append(" & ".join(map(str,cols))+r"\\")


def table(label,columns,head,body,caption,wide=False):
    typ="table*" if wide else "table"
    top=[r"\begin{"+typ+"}[t]",r"\centering\small",
         r"\setlength{\tabcolsep}{"+("4.2pt" if wide else "3pt")+"}",
         r"\begin{tabular}{@{}"+columns+r"@{}}",r"\toprule"]
    assert len(head)==len(columns)
    add(top,*head)
    top+=[r"\midrule"]
    assert all(s==r"\midrule" or s.count("&")==len(columns)-1 for s in body)
    tail=[r"\bottomrule",r"\end{tabular}",r"\caption{"+caption+"}",
          r"\label{tab:branches-"+label+"}",r"\end{"+typ+"}"]
    return "\n".join(top+body+tail)+"\n"


def archive(part,mock):
    if mock:
        assert part=="dev"
        # Synthetic random forward vectors enter through the test suites.
        direct=one.compute(part,fake=True)
        more=cal.compute(part,fake=True)
        wording=ask.compute(part,dummy=True)
    else:
        direct=read(one.file(part))
        more=read(cal.path(part))
        tag=ask_plan.verify() if part=="dev" else ask_plan.test_entry()
        folder=ask.design.ROOT/"result"
        pair=read(folder/f"gated-{part}.json")
        writer=read(folder/f"writer-{part}.json")
        assert pair["plan"]==writer["plan"]==tag
        wording=pair["data"]
        assert wording["questions"]==writer["data"]["questions"]
        for b in d.SIZES:
            for tagname in ("draft","cost"):
                assert wording["arms"][str(b)][tagname]==writer["data"]["arms"][str(b)][tagname]
        assert checksum(direct["registered"])==checksum(one.registry())
        assert cal.check()==more["plan"]
        assert more["provenance"]==checksum(read(cal.WEIGHTS)["params"])
        assert all(direct["receipt"][k]["columns"]==v for k,v in more["columns"].items())
        assert len(more["columns"])==24 and len(direct["receipt"])==76
        for method,b,h in wording["policies"]:
            if method in BASIC:
                assert h==direct["signals"][f"{b}/{method}/ordinary"]
            else:
                assert h==more["labels"][f"{b}/{method}"]
    assert direct["sanity"]==more["synthetic"]==mock
    assert direct["part"]==more["part"]==wording["part"]==part
    assert direct["all"]["summary"]==more["estimates"]["summary"]
    counts=direct["all"]["summary"]
    assert counts["ask"]["n"]==wording["pairs"]
    assert counts["micro"]["n"]==wording["n"]
    assert counts["all"]["n"]==counts["stable"]["n"]+counts["change"]["n"]
    return direct,more,wording


def write_csv(items):
    buf=io.StringIO()
    out=csv.DictWriter(buf,fieldnames=list(items[0]),lineterminator="\n")
    out.writeheader()
    out.writerows(items)
    return buf.getvalue()


def merge(direct,more,wording,mock):
    table_data={}
    scored=[]
    for group,analysis in (("single",direct["all"]),("extra",more["estimates"])):
        for key,report in sorted(analysis["methods"].items()):
            combined=None
            pieces=key.split("/")
            if len(pieces)==3:
                b,model,version=pieces
                life=wording["arms"][b]["actions"]
                if group=="single" and model in BASIC and version=="ordinary":
                    combined=life[model]
                if group=="extra" and version=="marginal" and model in ("related","pseudo"):
                    if not mock:
                        combined=life[model+"/marginal"]
            results=report["results"]
            n=report["sizes"]
            row=dict(study=group,system=key,seeds=n)
            for metric in stats.NAMES:
                rec=results[metric]
                row[metric]=rec["value"]
                row[metric+"_draws"]=rec["n"]
                row[metric+"_lo"],row[metric+"_hi"]=rec["interval"] or (None,None)
            if combined:
                assert len(combined["recall"])==n
                for unit,metric in (("turn","micro"),("paired","ask")):
                    val=combined[unit]["decision"]
                    assert np.isclose(row[metric],val,atol=1.e-12,rtol=0.)
                    assert -1.e-12<=combined[unit]["exact"]<=combined[unit]["f"]+1.e-12<=val+2.e-12
                for label,method in [("recall","recall"),("ask_f1","gated")]:
                    row[label]=float(np.mean(combined[method]))
                for unit in ("turn","paired"):
                    for metric in ("exact","f"):
                        row[unit+"_"+metric]=combined[unit][metric]
                assert np.isclose(row["recall"],row["more"])
            else:
                for k in ("recall","ask_f1","turn_exact","turn_f","paired_exact","paired_f"):
                    row[k]=None
            label=group+"/"+key
            assert label not in table_data
            table_data[label]=row
            scored.append(row)
    assert len(scored)==92+104
    return table_data,write_csv(scored)


def comparison(data,direct,more,wording,part):
    split="development" if part=="dev" else "test"
    cross=direct["all"]["summary"]
    summary=[]
    for arm in one.p.surface.MODES:
        score=data["single/"+arm]
        add(summary,"",LABELS[arm],*[value(score[k]) for k in ("micro","macro","all","ask")],
            *[r"\textendash"]*4)
    for b in d.SIZES:
        for group,methods in (("single",BASIC),("extra",EXTRA)):
            summary.append(r"\midrule")
            for j,arm in enumerate(methods):
                variant="ordinary" if group=="single" else "marginal"
                row=data[f"{group}/{b}/{arm}/{variant}"]
                name=("Direct pool" if group=="extra" and arm=="direct" else LABELS[arm])
                add(summary,str(b)+"B" if j==0 else "",name,
                    *[value(row[k]) for k in ("micro","macro","all","ask","recall","ask_f1","paired_f","paired_exact")])
    cap=(
        r"ShARC "+split+r" results in percent. We score "+f'{cross["micro"]["n"]:,}'+
        r" decisions (Micro and Macro), "+f'{cross["all"]["n"]:,}'+
        r" complete pairs (Both) and "+str(cross["ask"]["n"])+r" pairs with a question on just one side (Ask). "
        r"For readers with a shared writer, $R$ is recall on all requests and $Q$ averages word $F_1$ on those requests with zeros for missed decisions. "
        r"$F$ and EM give Ask credit for word $F_1$ and exact wording, respectively. "
        r"Within each size the first six rows use individual readers with scores averaged over available runs. "
        r"The next five use extra supervision and average probabilities before decoding. D, S, C and P refer to direct, separate, coupled and permuted training. "
        r"Blanks indicate combinations outside the registered wording study."
    )
    assessed=table("all","llrrrrrrrr",("Size","Reader","Micro","Macro","Both","Ask",r"$R$",r"$Q$",r"$F$","EM"),
                   summary,cap,True)
    delta=[]
    for b in d.SIZES:
        if delta:
            delta.append(r"\midrule")
        for j,baseline in enumerate(ask.CONTROLS):
            key=f"{b}/coupled/ordinary"
            other=f"{b}/{baseline}/ordinary"
            test,=[t for t in direct["all"]["contrasts"] if t["a"]==key and t["b"]==other]
            seed=direct["seeds"][key+" vs "+other]["delta"]["seed"]
            rec=test["delta"]["ask"]
            a=wording["choice"]["contrasts"][f"{b}/{baseline}"]
            assert a["n"]==wording["pairs"] and test["clusters"]==a["contributing"]
            assert np.isclose(a["mean"],data["single/"+key]["paired_f"]-data["single/"+other]["paired_f"])
            add(delta,f"{b}B" if not j else "",LABELS[baseline],*[value(v,1) for v in seed],
                value(rec["value"]),interval(rec["interval"]),prob(test["adjusted"]),
                value(a["mean"]),interval(a["interval"]))
    cap=(
        r"Coupled minus the indicated reader on ShARC "+split+
        r" pairs with exactly one request (percentage points). The first three values correspond to seeds 27, 37 and 47. Ask uses decision accuracy, pointwise 95\% intervals and Holm-adjusted two-sided $p$-values over six comparisons. "
        r"$F$ incorporates the writer and uses simultaneous 95\% intervals across its six differences. "
        r"The "+str(cross["ask"]["groups"])+r" source groups contribute up to "+str(cross["ask"]["peak"])+r" pairs each."
    )
    tests=table("ask","llrrrrlrrl",("Size","Control","27","37","47","Ask","Interval",r"$p$",r"$F$","Interval"),
                delta,cap,True)
    writer=[]
    w0=wording["arms"]["4"]["draft"]["labels"]
    assert w0==wording["arms"]["8"]["draft"]["labels"]
    for b in d.SIZES:
        if writer:
            writer.append(r"\midrule")
        reports=wording["arms"][str(b)]["draft"]["writers"]
        for i,m in enumerate(PHRASE):
            info=reports[m]
            k="history" if m in ("blank","reversed") else "all"
            detail=info[k]
            if m=="write":
                gain=ci=r"\textendash"
            else:
                res=wording["questions"]["contrasts"][str(b)+"/"+m]
                assert res["n"]==detail["n"]
                assert np.isclose(res["mean"],reports["write"][k]["f"]-detail["f"])
                gain,ci=value(res["mean"]),interval(res["interval"])
            add(writer,str(b)+"B" if not i else "",LABELS[m],value(info["all"]["exact"]),value(info["all"]["f"]),
                value(info["weighted"][1]),value(info["history"]["f"]),info["all"]["repeats"],info["all"]["empty"],gain,ci)
    cap=(
        "Wording on the "+str(w0["requested"])+" ShARC "+split+
        r" requests, independent of the reader. EM and $F_1$ use all requests, Ref weights the "+str(w0["unique"])+
        r" distinct references equally and Late restricts $F_1$ to the "+str(w0["with_history"])+
        r" requests with history. Repeat and Empty count copies of previous questions and missing or incomplete outputs. "
        r"Gain is fitted minus control in $F_1$ points, using Late for exchanges or blanks and all requests otherwise. "
        r"Intervals cover eight contrasts simultaneously at the 95\% level."
    )
    words=table("writer","llrrrrrrrl",("Size","Writer","EM",r"$F_1$","Ref","Late","Repeat","Empty","Gain","Interval"),
                writer,cap,True)
    return {"actions":assessed,"difference":tests,"wording":words}



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=("check","dev","test"))
    parser.add_argument("--layout",action="store_true",help="Save synthetic layout only under scratch")
    args=parser.parse_args()
    mock=args.part=="check"
    part="dev" if mock else args.part
    assert mock or not args.layout
    a,c,w=archive(part,mock)
    data,rows=merge(a,c,w,mock)
    tables=comparison(data,a,c,w,part)
    digest=checksum(dict(analysis=checksum(a),calibration=checksum(c),writing=checksum(w),
                         file=identity(__file__),tables=tables,rows=rows))
    assert len(rows.splitlines())==197
    print("synthetic" if mock else part,"verified",len(data),len(tables),digest)
    if mock and not args.layout:
        return
    if args.layout:
        target=PUBLIC/"synthetic-layout"/digest
        target.mkdir(parents=True,exist_ok=True)
        print(target)
    else:
        out=PUBLIC/part/digest
        out.mkdir(parents=True,exist_ok=True)
        target=DISPLAY
        (out/"sharc.csv").write_text(rows)
        print(out)
    for name,latex in tables.items():
        dest=target/f"branches-{name}-{part}.tex"
        dest.write_text(latex)
        assert dest.read_text()==latex
    for b in d.SIZES:
        for k in (f"single/{b}/coupled/ordinary",f"extra/{b}/related/marginal"):
            out=data[k]
            print(k,*[out[q]for q in ("micro","macro","all","ask","paired_f")])


if __name__=="__main__":
    main()

