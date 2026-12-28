"""Check every selected decision against source outcomes and produce primary tables.

No optimizers called here. The article uses an a priori display order, including
low results, and a separate decision on the original paired comparison.
"""
import argparse
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np

from . import efficient, local_vote, measure, rankings, seal, upper_gap
from .engine import RUN, atomic, checksum
from .make import load
from .search import SEEDS, SIZES

PAPER=Path("docs/paper/revisit")
SAVE=RUN/"paper"/"comparisons"
BASELINE=[
    ("base","Instruction"),("blank","No reply"),("checklist","Checklist"),("double","Two calls"),
    ("reason_vote","Vote over notes"),("thinking","Reasoning mode"),("rules","Hand program"),
]
SEARCH=[
    ("bm25","BM25"),("ace","ACE"),("gepa","GEPA"),("experience","Experience bank"),
    ("prompt","Prompt edits"),("single","Single round"),
]
TRAIN=[
    ("sft","SFT menu"),("grpo","GRPO menu"),("ppo","PPO menu"),
    ("target-sft","SFT binary"),("target-grpo","GRPO binary"),
    ("fused-sft","SFT local"),("fused-grpo","GRPO local"),
]
READER=[
    ("whole","Starting reader"),("hidden","Turn search"),("paired","Linked search"),
    ("canonical","Local names"),("symmetric","Three views"),("key_numbers","Key and numbers"),
    ("factor-four-final","Shortlist, set score"),
    ("early/both-joint","Nonnegative votes"),
    ("local/constant-individual","Window, turn loss"),
    ("local/constant-joint","Window, set loss"),
    ("local/conditional-joint","Adaptive, set loss"),
]
ROWS=[BASELINE, SEARCH, TRAIN, READER]
SHORT=("base","rules","bm25","ace","gepa","experience","sft","grpo","ppo",
       "target-sft","target-grpo","fused-sft","fused-grpo",
       "single","whole","hidden","paired","key_numbers","local/constant-individual","local/constant-joint")
FIELDS=("joint","hit","full","unsupported","post_unsupported")
TOL=1e-12


def normalized(x, part, n):
    if "means" in x:
        assert len(x["groups"])==n
        if "source" in x["groups"][0]:
            for g,r in zip(x["groups"],load(part)[::4],strict=True):
                assert g["source"]==r["source"]
        else:
            assert set(x["groups"][0])=={"full","joint","unsupported"} and "actions" in x
        per={f:[row[f] for row in x["groups"]] for f in FIELDS if f in x["groups"][0]}
        avg=x["means"]
    else:
        per=x["outcomes"]
        avg=x["scores"]
    assert all(len(per[f])==n for f in ("joint","full","unsupported"))
    for f in per:
        if f in FIELDS:
            assert isclose(mean(per[f]),avg[f],abs_tol=TOL)
    assert all(0<=avg[f]<=1 for f in FIELDS)
    assert all(u<=v for u,v in zip(per["full"],per["joint"],strict=True))
    return {k:avg[k] for k in FIELDS}, per["joint"]


def sources(b,part):
    keys=[r["source"] for r in load(part)[::4]]
    assert len(keys)==len(set(keys))==(192 if part=="dev" else 1024)
    return keys


def read_baselines(b,part):
    for name,paths in rankings.standard(b,part):
        if not all(f.exists() for f in paths):
            if part=="test":
                raise FileNotFoundError(paths)
            continue
        yield name,[seal.read(f) for f in paths]
    seedwise=seal.read(local_vote.ROOT/part/f"{b}.json")["rows"]
    for name,runs in seedwise.items():
        if name=="reference":
            continue
        assert tuple(r["seed"] for r in runs)==SEEDS
        yield "local/"+name,[r["approved"] for r in runs]
    for name,runs in seal.read(efficient.ROOT/part/f"{b}.json")["results"].items():
        yield "early/"+name,runs["approved"]


def verify(b,part):
    keys=sources(b,part)
    rank=seal.read(rankings.ROOT/f"{part}.json")
    full=seal.read(upper_gap.ROOT/part/f"methods-{b}.json")
    values=full["results"]
    assert full["source_key"]==checksum(keys) and rank["design"]==checksum(rankings.spec())
    if part=="test":
        assert len(rank["scores"][str(b)])==117 and len(values)==137
    out={}
    for name,runs in read_baselines(b,part):
        assert len(runs) in (1,3) and name not in out
        data=[normalized(r,part,len(keys)) for r in runs]
        v={k:mean(c[k] for c,_ in data) for k in FIELDS}
        rates=[mean(z) for z in zip(*(x[1] for x in data),strict=True)]
        assert isclose(v["joint"],mean(rates),abs_tol=TOL)
        assert v["full"]<=v["joint"]<=v["hit"]
        assert isclose(v["joint"],values[name]["estimate"],abs_tol=TOL)
        vec=np.asarray(rates,dtype=float if "/" in name else None)
        assert checksum(vec.tolist())==values[name]["source_checksum"],name
        if name in rank["scores"][str(b)]:
            assert isclose(v["joint"],rank["scores"][str(b)][name]["mean"],abs_tol=TOL)
        out[name]=dict(average=v,runs=[z[0] for z in data],joint=[x[1] for x in data])
    assert set(out)<=set(values)
    return out,full


def check_primary(b,part,table):
    z=seal.read(RUN/"analysis"/part/str(b)/"primary.json")
    raw=table["paired"]["joint"]
    comp=table["hidden"]["joint"]
    x=np.subtract(raw,comp)
    stats=measure.inference(x.mean(axis=0))
    assert all(z["joint"][k]==v for k,v in stats.items())
    assert z["joint"]["deltas"]==x.mean(axis=1).tolist()
    pairs={}
    for k in ("joint","full","hit","unsupported","post_unsupported"):
        diffs=[a[k]-h[k] for a,h in zip(table["paired"]["runs"],table["hidden"]["runs"],strict=True)]
        assert all(isclose(v,w,abs_tol=TOL) for v,w in zip(diffs,z[k]["deltas"],strict=True))
        pairs[k]=z[k]
    transitions=[]
    for t,r,h in zip(SEEDS,raw,comp,strict=True):
        counts=Counter(zip(r,h,strict=True))
        assert sum(counts.values())==len(r)
        transitions.append(dict(trial=t,repaired=counts[1,0],broken=counts[0,1],
                                both=counts[1,1],neither=counts[0,0]))
    return dict(contrasts=pairs,transitions=transitions)


def describe(table,summaries,part):
    doc={}
    for b in SIZES:
        d=check_primary(b,part,table[b])
        root=summaries[b]
        doc[b]=dict(primary=d,leaders={k:root[k] for k in ("upper","best","driver","gap","candidates")})
    raw=[doc[b]["primary"]["contrasts"]["joint"]["p"] for b in SIZES]
    for b,p in zip(SIZES,measure.holm(raw),strict=True):
        info=doc[b]["primary"]
        z=info["contrasts"]
        info["holm"]=p
        info["gates"]=dict(joint=z["joint"]["delta"]>0 and p<.05,
                           full=z["full"]["delta"]>0,risk=z["unsupported"]["upper"]<=.01)
        info["pass"]=all(info["gates"].values())
        print(part,b,"gates",info["gates"],"joint/full/risk/limit",
              *[round(z[k]["delta"]*100,3) for k in ("joint","full","unsupported")],
              round(z["unsupported"]["upper"]*100,3),flush=True)
    return doc


def center(both,part):
    lines=[r"\begin{table*}[t]\centering\small",
           r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
           r"\toprule & \multicolumn{4}{c}{Qwen3-4B}&\multicolumn{4}{c}{Qwen3-8B}\\",
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
           r"Policy"+2*r" & Four & Turn & Full & Error"+r"\\\midrule"]
    for methods in ROWS:
        for name,label in methods:
            if name not in SHORT:
                continue
            if not all(name in x for x in both.values()):
                assert part=="dev"
                continue
            cells=[label]
            for b in SIZES:
                v=both[b][name]["average"]
                cells.extend([f"{100*v[k]:.2f}" for k in FIELDS[:4]])
            lines.append(" & ".join(cells)+r"\\")
        lines.append(r"\addlinespace[2pt]")
    n="1,024 held-out" if part=="test" else "192 development"
    lines[-1]=r"\bottomrule\end{tabular*}"
    lines.extend([rf"""\caption{{Success and errors on {n} sources (\%). Four requires four correct decisions.
Turn scores each decision separately. Full additionally requires a correct summary after each question, using
the same final reader. Error measures unsupported closures per turn. Lower is better for Error.
We average the scores of the three runs for each randomized method. All rows read one interview at a time.}}
\label{{tab:menu-summary}}\end{{table*}}"""])
    return "\n".join(lines)+"\n"


def detail(both,part):
    lines=[r"\begin{table*}[t]\centering\small",
           r"\setlength{\tabcolsep}{2pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}",
           r"\toprule & \multicolumn{5}{c}{4B}&\multicolumn{5}{c}{8B}\\",
           r"\cmidrule(lr){2-6}\cmidrule(l){7-11}",
           "Policy"+2*r" & 27 & 37 & 47 & Full & Final"+r"\\\midrule"]
    for methods in ROWS:
        for name,label in methods:
            if not all(name in x for x in both.values()):
                assert part=="dev"
                continue
            cells=[label]
            for b in SIZES:
                v=both[b][name]
                j=[f"{100*r['joint']:.1f}" for r in v["runs"]]
                cells.extend(j if len(j)==3 else [r"\multicolumn{3}{c}{"+j[0]+"}"])
                cells.extend([f"{100*v['average'][k]:.1f}" for k in ("full","post_unsupported")])
            lines.append(" & ".join(cells)+r"\\")
        lines.append(r"\addlinespace[2pt]")
    lines[-1]=r"\bottomrule\end{tabular*}"
    stage="Held-out" if part=="test" else "Development"
    lines.extend([rf"""\caption{{{stage} scores (\%). Columns 27, 37 and 47 give four-decision success separately
by seed. A centered score is for a single run. Full averages complete interview success. Final counts turns
ending in an unsupported summary, including summaries after an incorrect question. It differs from Error
in Table~\ref{{tab:menu-summary}}, which counts an unsupported decision at the first step.}}
\label{{tab:menu-detail}}\end{{table*}}"""])
    return "\n".join(lines)+"\n"


def run(part):
    if part=="test":
        assert all(seal.finished(b) for b in SIZES)
    tables={}
    ranks={}
    for b in SIZES:
        tables[b],ranks[b]=verify(b,part)
    doc=describe(tables,ranks,part)
    dst=SAVE/part
    (seal.commit if part=="test" else atomic)(dst/"numbers.json",dict(part=part,fields=tables,audit=doc))
    for key,text in (("menu-summary",center(tables,part)),("menu-detail",detail(tables,part))):
        (PAPER/f"{key}.tex").write_text(text)
    print(part,"all gates",all(d["primary"]["pass"] for d in doc.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test"))
    run(p.parse_args().part)
