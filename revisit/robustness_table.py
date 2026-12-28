"""Source, seed and topic sensitivity. Never choose an outcome by its sign."""
import argparse
from math import isclose
from statistics import mean

from . import lineage, main_result, measure, seal, sensitivity
from .engine import RUN, checksum
from .search import SEEDS

PAPER = main_result.PAPER
FIELDS = {"joint": "Four", "hit": "Turn", "full": "Full", "unsupported": "Error"}
FILTER = {
    "new": "New anchor",
    "new_items": "Both objects new",
    "new_purposes": "Both goals new",
    "novel_pair": "New associations",
    "new_voice_structure": "New wording",
}


def collect(part):
    if part == "test":
        for b in (4,8):
            assert seal.finished(b)
    s = seal.read(sensitivity.HERE/(part+".json"))["results"]
    nums = seal.read(main_result.SAVE/part/"numbers.json")["audit"]
    source = seal.read(lineage.HERE/f"{part}.json")
    n = len(source)
    topic = {}
    for b in ("4", "8"):
        y = nums[b]["primary"]
        assert s[b]["pass"] == y["pass"] and isclose(s[b]["holm"], y["holm"])
        t = seal.read(lineage.HERE/f"by-topic-{part}-{b}.json")
        topic[b] = t
        raw = {}
        for arm in ("paired","hidden"):
            for trial in SEEDS:
                rows = seal.read(RUN/"analysis"/part/b/f"{arm}-{trial}.json")["groups"]
                assert len(rows) == n and [x["source"] for x in rows] == [x["source"] for x in source]
                raw[arm,trial] = rows
        for field in FIELDS:
            a = s[b][field]
            z = a["original"]
            d = a["sensitivity"]
            u = t[field]["topics"]
            assert z == y["contrasts"][field]
            assert z["n"] == d["n"] == u["n_sources"] == n
            assert u["n_clusters"] == len({v["topic"] for v in source})
            estimates = []
            def close(x,r):
                assert isclose(x,r,abs_tol=1e-12),(field,x,r)
            for trial in SEEDS:
                x = [p[field]-h[field] for p,h in zip(raw["paired",trial],raw["hidden",trial],strict=True)]
                estimates.append(x)
            for j,x in enumerate(estimates):
                close(mean(x),d["seeds"][j])
                close(mean(mean(v) for k,v in enumerate(estimates) if k!=j),d["leave_one_out"][j])
            across = list(map(mean,zip(*estimates,strict=True)))
            close(mean(across),d["mean"])
            close(mean(across),u["delta"])
            close(mean(across),z["delta"])
            assert sum(r>0 for r in across)==d["cases_up"] and sum(r<0 for r in across)==d["cases_down"]
            for k in FILTER:
                selected=[v for v,g in zip(across,source,strict=True) if g[k]]
                sub=t[field]["subsets"][k]
                assert sub["n"]==len(selected)
                close(sub["delta"],mean(selected))
        print(b,part,"paired",s[b]["pass"],"holm",s[b]["holm"],"conditional",y["gates"],flush=True)
    assert measure.holm([s[b]["joint"]["original"]["p"] for b in ("4","8")]) == [s[b]["holm"] for b in ("4","8")]
    print("Input check",checksum([s,nums,source,topic]))
    return s,topic


def num(v,places=1):
    value = round(float(100*v),places)
    return f"{value+0.0:.{places}f}"


def interval(v):
    x,y = v
    assert x<=y
    return "$[" + num(x) + "," + num(y) + "]$"


def row(*values):
    return " & ".join(str(v) for v in values)+r"\\"


def render(part, s, t):
    label = "Development" if part=="dev" else "Test"
    count = t["4"]["joint"]["topics"]["n_clusters"]
    out=[
        r"\begin{table*}[t]\centering\small",
        r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
        r"& & & \multicolumn{3}{c}{Omit seed} & \multicolumn{3}{c}{Resampling unit} & Bound\\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        row("Size","Metric",r"$\Delta$",*SEEDS,"Source","Topic","Source + seed",r"$U_{.95}$"),
        r"\midrule",
    ]
    for b in ("4","8"):
        for field,name in FIELDS.items():
            z=s[b][field]["original"]
            d=s[b][field]["sensitivity"]
            u=t[b][field]["topics"]
            out.append(row(b+"B" if field=="joint" else "",name,num(z["delta"],2),
                           *map(num,d["leave_one_out"]),interval([z["lo"],z["hi"]]),
                           interval([u["lower"],u["upper"]]),interval(d["two_way"]),num(d["upper"],2)))
        if b=="4":
            out.append(r"\addlinespace[3pt]")
    out.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{"+label+r" differences in points, linked feedback minus hidden links. "
        "Omission columns average over the two remaining runs. Brackets show the middle 95\\% of 10,000 "
        "resamples of sources, of "+str(count)+" topics keeping all their sources together, or of sources and "
        r"seeds crossed. $U_{.95}$ is the separate one-sided bound for independent sources. A positive Error "
        r"difference means more unsupported closures. Only Four enters the two-sided primary test.}",
        r"\label{tab:source-checks}\end{table*}",
    ])
    return out


def slices(s,t):
    out=[
        r"\begin{table}[t]\centering\small",
        r"\setlength{\tabcolsep}{1.9pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}\toprule",
        row("Subset", "$n$", "4B","8B"),r"\midrule",
    ]
    for k,name in FILTER.items():
        z=[t[b]["joint"]["subsets"][k] for b in ("4","8")]
        assert z[0]["n"]==z[1]["n"]
        out.append(row(name,f"{z[0]['n']:,}",*(num(q["delta"],2) for q in z)))
    out += [
        r"\bottomrule\end{tabular*}",
        r"\caption{Change in Four (points) for overlapping subsets. For new associations both "
        r"object--goal pairs must be unseen. New wording requires trigram Jaccard similarity below .57 "
        r"after normalizing colors and numbers. An anchor is the initial event prompt's topic and cue.}",
        r"\label{tab:reuse}\end{table}",
    ]
    def value(field,k,part="original"):
        return " and ".join("$"+num(s[b][field][part][k],2)+"$" for b in ("4","8"))

    def range_omitting(b):
        a=s[b]["joint"]["by_group"]
        v=[sl["leave_out"] for rec in a.values() for sl in rec["slices"].values()]
        return "$"+num(min(v),2)+"$ to $"+num(max(v),2)+"$"
    out += [
        r"\paragraph{Sensitivity to repeated material.}",
        r"Table~\ref{tab:source-checks} separates rerunning the search from changing the sample of interviews. "
        "Omitting one category at a time across the four design factors gives a range of "
        +range_omitting("4")+" points at 4B and "+range_omitting("8")+" at 8B. "
        r"Table~\ref{tab:reuse} restricts the sources without changing the policies. "
        "We define novelty relative to all earlier pools. The registered upper limits for additional "
        "unsupported closures are "+value("unsupported","upper")+" points at 4B and 8B, respectively. "
        "The bounded calculation gives "+value("unsupported","upper","sensitivity")+" points.",
    ]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("part",choices=("dev","test"))
    part=p.parse_args().part
    s,t=collect(part)
    lines=render(part,s,t)+slices(s,t)
    (PAPER/"source-checks.tex").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
