"""Render support and missing-rule controls, verifying recorded counts."""
import argparse
from pathlib import Path

import numpy as np

from . import context_study as exp
from .engine import checksum
from .seal import read,commit

PAPER=Path("docs/paper/revisit")
LOCK="77029fde0102898bebb4cf7f3141f758f7e13cf73b5dde136b368f05aa708bd3"

DYNAMIC=(
    ("prior","Context alone"),
    ("tabular/free","Pooled table"),
    ("tabular/allow","Table with filter"),
    ("pooled/allow","Log probabilities"),
    ("mean/allow","No reply effect"),
    ("removed/allow","Rule withheld"),
    ("split/allow","Separate slopes"),
    ("fixed/allow","Fixed subtraction"),
    ("vary/allow","Fitted subtraction"),
    ("context/free","All views, raw"),
    ("context/allow","All views, filter"),
    ("context/macro","Also balance"),
    ("direct/allow","Direct only"),
    ("separate/allow","Exclude linked"),
    ("pseudo/allow","Replace by shuffled"),
    ("all/allow","All 12 adapters"),
)
DISPLAY=("micro","macro","all","ask")


def reconcile(bundle):
    n=bundle["estimates"]["summary"]["micro"]["n"]
    allrows={}
    assert len(bundle["columns"])==72
    assert len(bundle["differences"])==28
    assert bundle["subgroups"]["4"]["outside"]==bundle["subgroups"]["8"]["outside"]
    stats=bundle["estimates"]["methods"]
    assert set(stats)==set(bundle["labels"]) and len(stats)==74
    for b in (4,8):
        tag=str(b)
        sub=bundle["subgroups"][tag]
        group=sub["states"]
        changes=sub["changes"]
        assert sum(z["n"] for z in group.values())==n
        assert sum(z["outside"]for z in group.values())==sub["outside"]
        for z in group.values():
            assert sum(z["counts"])==z["n"]
        for key in group["empty"]["hits"]:
            idx=f"{b}/{key}"
            values=stats[idx]["results"]
            out={k:values[k]["value"] for k in DISPLAY}
            hits={k:g["hits"][key]for k,g in group.items()}
            assert abs(n*out["micro"]-sum(hits.values()))<1.e-7
            assert abs(out["macro"]-sum(values[k]["value"]for k in exp.stats.LABEL)/4)<1.e-10
            if key.startswith("mean/") or key=="prior":
                assert out["ask"] in (0.,None)
            if key.endswith("/allow"):
                name=key.split("/")[0]
                before=stats[f"{b}/{name}/free"]["results"]["micro"]["value"]
                repair=changes[name]
                assert repair["regressions"]<=sub["outside"]
                assert repair["repairs"]+repair["regressions"]<=repair["changed"]
                assert abs((out["micro"]-before)*n-repair["repairs"]+repair["regressions"])<1.e-7
            if idx in bundle["differences"]:
                target=stats[f"{b}/"+exp.FOCUS]["results"]
                for field in DISPLAY:
                    contrast=bundle["differences"][idx][field]
                    if out[field] is not None:
                        assert abs(target[field]["value"]-out[field]-contrast["value"])<1.e-10
            allrows[idx]=dict(points=out,hits=hits)
    return allrows


def percent(value):
    return f"{100*value:.2f}"if value is not None else "---"


def latex_row(cells):
    return " & ".join(cells)+r" \\"


def table(data,part):
    stage="development (out of fold)"if part=="dev"else "test"
    lines=[
        r"\begin{table*}[t]\centering\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{8}{r}@{}}\toprule",
        r"&\multicolumn{4}{c}{Qwen3-4B}&\multicolumn{4}{c}{Qwen3-8B}\\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        latex_row(["Reader",*(["Micro","Macro","Both","Switch"]*2)]),
        r"\midrule",
    ]
    for k,name in DYNAMIC:
        if k in ("pooled/allow","context/free","direct/allow"):
            lines.append(r"\addlinespace[3pt]")
        heading=r"\emph{"+name+"}"if k==exp.FOCUS else name
        lines.append(latex_row([heading,*[percent(data[f"{b}/{k}"]["points"][q])for b in (4,8)for q in DISPLAY]]))
    lines.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{ShARC "+stage+r""" accuracy in percent. Micro scores rows, Macro averages the four recalls,
Both requires the two actions on a shared prefix, and Switch restricts Both to pairs where the need to
ask changes. Context alone predicts the most frequent action for the presence or absence of
background or replies. The second, third and fourth blocks use the support filter, except for the raw
row. The final block varies the adapter set while holding the three input views fixed. Italics mark
the designated setting at both sizes. The larger model is the focus of this supplementary study.}""",
        r"\label{tab:rule-effect-"+part+r"}\end{table*}",
    ])
    return "\n".join(lines)+"\n"


def publish(part):
    assert exp.confirm()==LOCK
    if part=="test":
        exp.barrier.verify()
    exp.pin()
    report=read(exp.destination(part))
    assert report["plan"]==LOCK and report["part"]==part and not report["fake"]
    assert report["weights"]==checksum(read(exp.MODEL))
    source=read(exp.primary.file(part))
    assert all(source["receipt"][k]["columns"]==v for k,v in report["columns"].items())
    data=reconcile(report)
    paper=table(data,part)
    memo=dict(archive=checksum(report),rows=data,table=checksum(paper))
    commit(exp.ROOT/"tables"/part/(checksum(memo)+".json"),memo)
    (PAPER/f"rule-effect-{part}.tex").write_text(paper)
    print("Verified",len(data),checksum(memo))
    for b in exp.data.SIZES:
        k=str(b)
        print(k,"exceptions",report["subgroups"][k]["outside"],report["subgroups"][k]["changes"]["context"])
        print("usage",report["costs"][f"{b}/context"])
        for name in ("pooled/allow","split/allow","tabular/free","pseudo/allow"):
            diff=report["differences"][f"{b}/{name}"]
            print("vs.",name,*(diff[key]for key in ("micro","macro","ask")))


def check():
    bundle=exp.compute("dev",fake=True)
    data=reconcile(bundle)
    for part in ("dev","test"):
        tex=table(data,part)
        assert all(row.count("&")==8 for row in tex.splitlines()
            if row.endswith(r"\\")and r"\multicolumn"not in row)
    print("Passed support and row checks",len(data))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test","check"))
    choice=p.parse_args().part
    if choice=="check":check()
    else:publish(choice)

