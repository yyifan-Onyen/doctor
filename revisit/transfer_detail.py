"""Development stress tests. Display all structural rows and masked judgments."""
import argparse
from pathlib import Path
from statistics import mean

from . import link_transfer, link_diverse, motive, motive_frames, motive_match, seal
from .engine import checksum

PAPER=Path("docs/paper/revisit")
SIZES=("4","8")
LINKS=(("Together",link_transfer.FOLDER),("Separate",link_diverse.ROOT))
MOTIVES=(("Generated",motive.ROOT),("Fixed",motive_frames.ROOT),("Crossed",motive_match.ROOT))


def receipt(folder,mode):
    base=seal.read(folder/("all.json" if folder in [c[1] for c in LINKS] else "report.json"))
    if mode=="report":
        return base
    doc=seal.read(folder/"audited.json")
    assert base["design"]==doc["design"]
    for b in SIZES:
        u,v=[r["results"][b] for r in [base,doc]]
        assert u["summary"]["all"]==v["summary"]["all"]
        field="records" if "records" in u else "results"
        assert checksum(u[field])==checksum(v[field])
    return doc


def links(mode):
    lines=[r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}
\toprule
Writer & Set & $n$ & Found & Size & Once & Twice & Order & Local & Given & Both & Miss & Gain & Loss\\
\midrule"""]
    for kind,folder in LINKS:
        doc=receipt(folder,mode)
        if mode=="audited":
            audit=doc["audit"]
            print(kind,"audit",[(sum(x),len(x)) for x in audit["checks"]],audit["scores"])
        for part in (["all","checked"] if mode=="audited" else ["all"]):
            for b in SIZES:
                item=doc["results"][b]["summary"][part]
                n=item["n"]
                data=[kind if part=="all" and b=="4" else "",part.title() if b=="4" else "",
                      str(n) if b=="4" else "",str(item.get("detected",0)) if b=="4" else "",b+"B"]
                if not n:
                    data+=["--"]*9
                else:
                    for method in ("single","twice","parallel","atomic","known"):
                        data.append(str(item["totals"][method]["complete"]))
                    a=item["atomic"]
                    data.extend([str(a["both"]),str(a["composed_failures"]["twice"])])
                    data.extend(map(str,item["changes"]))
                    assert int(data[8])-int(data[6])==int(data[12])-int(data[13])
                    assert int(data[9])==a["both"]+a["neither"]
                    print(kind,part,b,n,*data[5:])
                lines.append(" & ".join(data)+r"\\")
            lines.append(r"\addlinespace[2pt]")
    lines[-1]=r"""\bottomrule
\end{tabular*}
\caption{Number of keys resolved in all four orientations. Found counts keys with a unique pair of shared terms after lexical filtering. Once and Twice read the whole key. Order matches in mention order and Local queries each link. Both fall back to Twice if the terms are ambiguous. Given supplies the intermediate terms to Local. Both counts keys with two correct component readings under Given. Miss counts those among them that Twice fails. Gain and Loss compare Local with Twice. The checked rows require agreement with an auxiliary model on all eight link probes.}
\label{tab:key-transfer}
\end{table*}"""
    return "\n".join(lines)+"\n"


def selected(kind,doc,part,b):
    byb=doc["results"][b]
    selector=doc["groups" if kind=="Crossed" else "ids"][part]
    return [byb["records"][i] for i in selector]


def describe(rows,method,cross):
    if not rows:return ["--"]*5
    v=[x[method] for x in rows]
    hit=mean(z["hit"] for z in v)
    extra=mean(z["unsupported"] for z in v)
    # In both designs one quarter of the binary judgments are positive.
    miss=4*(1-hit)-3*extra
    assert -1e-6<=miss<=1+1e-6
    if cross:
        assert abs(miss-mean(z["missed"] for z in v))<1e-9
    return [str(sum(z["joint" if cross else "all"] for z in v)),
            f"{100*hit:.1f}",f"{max(0.,100*miss):.1f}",f"{100*extra:.1f}",
            str(sum(z["paraphrase" if cross else "rephrased"] for z in v))]


def motives(mode):
    names=[("quote","Quote"),("direct2","Whole"),("separate","Two checks"),("separate4","Four checks")]
    controls=[("overlap","Overlap"),("rename-quote","Names + quote"),("rename-old","Names only"),
              ("old-anon","Meaning only"),("rename-preserve","Keep time"),("rename-anon","Names + mask")]
    lines=[r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrrrrrr@{}}
\toprule
 & & & & \multicolumn{5}{c}{4B} & \multicolumn{5}{c}{8B}\\
\cmidrule(lr){5-9}\cmidrule(l){10-14}
Frame & Test & $n$ & $k$ & All & Acc. & FN & FP & Para. & All & Acc. & FN & FP & Para.\\
\midrule"""]
    for kind,folder in MOTIVES:
        cross=kind=="Crossed"
        doc=receipt(folder,mode)
        if mode=="audited":
            print(kind,"audit",doc["review"]["control"],doc["review"]["counts"])
        for part in (["all","verified"] if mode=="audited" else ["all"]):
            for j,(tag,label) in enumerate(names+(controls if cross else [])):
                if part=="verified" and tag not in ("quote","direct2","separate","rename-anon"):
                    continue
                rows=[selected(kind,doc,part,b) for b in SIZES]
                n=len(rows[0])
                assert all(len(r)==n for r in rows)
                cost=1 if tag in ("overlap","rename-quote") else (4 if tag=="separate4" else 2)
                role=(kind if part=="all" else "Checked") if j==0 else ""
                data=[role,label,str(n) if j==0 else "",str(cost)]
                for query in rows:data.extend(describe(query,tag,cross))
                print(kind,part,n,tag,*data[4:])
                lines.append(" & ".join(data)+r"\\")
            lines.append(r"\addlinespace[2pt]")
    lines[-1]=r"""\bottomrule
\end{tabular*}
\caption{Purpose verification. The first two blocks use eight judgments per source and the third uses sixteen per pair. \emph{k} counts binary model calls per judgment before caching. All counts units with no errors. Acc., FN and FP are percentages over all judgments, supported claims and unsupported claims respectively. Para. counts successes on the two reworded timing variants with the correct candidate in each of the first two blocks. In the harder crossed block it requires all eight reworded claims, including foils. Checked rows restrict the preceding block to units confirmed by a second model.}
\label{tab:purpose-transfer}
\end{table*}"""
    return "\n".join(lines)+"\n"


def costs(mode):
    for _,root in LINKS+MOTIVES:
        writers=[root/f for f in ("raw.json","samples.json") if (root/f).is_file()]
        used=[root/f"reader-{b}.json" for b in SIZES]
        if mode=="audited":used.extend([root/f for f in ("review.json","audit.json") if (root/f).is_file()])
        print(root.name,[(p.name,round(seal.read(p)["seconds"],1)) for p in writers+used])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("report","audited"))
    mode=p.parse_args().mode
    a=links(mode)
    b=motives(mode)
    costs(mode)
    if mode=="audited":
        (PAPER/"key-counts.tex").write_text(a)
        (PAPER/"purpose-counts.tex").write_text(b)
