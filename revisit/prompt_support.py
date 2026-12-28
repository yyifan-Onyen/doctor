"""What could re-ranking the retained instructions fix on the same screening sources?"""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from . import baselines, long_optimizer
from .engine import RUN, cached, checksum, column, identity
from .make import load
from .record import grade, public
from .seal import commit, read
from .search import LIMIT, SEEDS, SIZES

ROOT = RUN/"prompt-support"
PAPER = Path("docs/paper/revisit")
NAMES = ("ace","gepa","experience")
LABELS = ("ACE","GEPA","Experience")


def instructions(d,a):
    if a=="gepa":
        texts = [c["instruction"] for c in d["candidates"]]
        scores = d["scores"]
    else:
        texts = [r["note"] for r in d["records"]]
        scores = [r["score"] for r in d["records"]]
    i=d["index"]
    assert scores[i]==max(scores)==d["screen"] and texts[i]==d["note"]
    assert len(texts)==len(scores)
    return list(zip(texts,scores,strict=True))


def support(hit):
    """Success with the selected policy, one global alternative or an oracle."""
    n=len(hit[0])
    assert n%4==0 and all(len(row)==n for row in hit)
    assert all(v in (0,1) for row in hit for v in row)
    solved=[[int(all(row[j:j+4])) for j in range(0,n,4)] for row in hit]
    global_best=max(map(sum,solved))
    set_upper=sum(map(max,zip(*solved,strict=True)))
    individual=list(map(max,zip(*hit,strict=True)))
    turn_upper=sum(all(individual[j:j+4]) for j in range(0,n,4))
    assert global_best<=set_upper<=turn_upper<=n//4
    return dict(each=list(map(sum,solved)),best=global_best,within=set_upper,cell=turn_upper,sets=n//4)


def run(b,a,t,longer=False):
    f=baselines.ROOT/str(b)/f"{a}-{t}"/"result.json"
    tag=f"opt-{a}-{t}"
    if longer:
        assert t==long_optimizer.TRIAL and a in long_optimizer.ALGOS
        tag=f"longopt-{a}-{t}"
        f=long_optimizer.HERE/str(b)/tag/"result.json"
    obj=read(f)
    assert obj["feedback"]<=LIMIT and obj["seed"]==t and obj["algo"]==a
    assert obj["feedback"]==sum(c["feedback"] for c in obj["ledger"])
    screen=[entry for entry in obj["ledger"] if entry["role"]=="screen"]
    rows=load("screen")
    turns=list(map(public,rows))
    assert len(turns)==1024
    assert len({x["source"] for x in rows})==256
    assert all(len({x["source"] for x in rows[i:i+4]})==1 for i in range(0,len(rows),4))
    hits=[]
    digests=[]
    sources={str(f):identity(f)}
    for col,(text,score) in zip(screen,instructions(obj,a),strict=True):
        inputs=baselines.prompts(turns,a,text)
        p=column(b,tag,col["tag"])
        meta=read(p.with_suffix(".json"))
        assert col["digest"]==checksum(inputs)==meta["digest"] and col["clipped"]==0
        assert meta["limit"]==1 and meta["temperature"]==0
        data=cached(b,tag,col["tag"])
        assert len(data)==col["n"]==len(rows) and all(x["finish"]=="menu" and x["output"]==1 for x in data)
        observed=[grade(x,z["text"])["hit"] for x,z in zip(rows,data,strict=True)]
        assert mean(observed)==score,(b,a,t,score,mean(observed))
        hits.append(observed)
        digests.append(col["digest"])
        sources[str(p)]=identity(p)
        sources[str(p.with_suffix(".json"))]=identity(p.with_suffix(".json"))
    result=support(hits)
    result.update(selected=result["each"][obj["index"]],retained_start=(obj["index"]==0),
                  same_text=(digests[obj["index"]]==digests[0]),distinct=len(set(digests)),tested=len(screen),
                  distinct_success=len({tuple(v) for v in hits}),feedback=obj["feedback"],
                  records=sources,code=identity(__file__))
    assert result["selected"]<=result["best"]
    print(b,a,t,result["distinct"],result["selected"],result["best"],result["within"],result["cell"],flush=True)
    return result


def table(rows):
    lines=[r"\begin{table}[t]\centering\small",r"\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrr@{}}\toprule",
        r"& Search & Texts & Used & Best & Set & Turn\\\midrule"]
    for b in SIZES:
        for i,(a,label) in enumerate(zip(NAMES,LABELS,strict=True)):
            xs=[rows[f"{b}-{a}-{t}"] for t in SEEDS]
            line=[f"{b}B" if i==0 else "",label]
            line.extend(f"{mean(x[k] for x in xs):.1f}" for k in ("distinct","selected","best","within","cell"))
            lines.append(" & ".join(line)+r"\\")
        lines.append(r"\midrule")
    lines[-1]=r"\bottomrule\end{tabular*}"
    lines.extend([
        r"\caption{Screening only. Texts counts distinct instructions or playbooks tried in one run. "
        r"The other entries count solved sources out of 256. Used is the optimizer's own choice and "
        r"Best the single text that solves the most sets. Set and Turn let an oracle choose again for each "
        r"source or each individual decision. Counts are averaged over the three runs.}",
        r"\label{tab:prompt-support}\end{table}",
    ])
    (PAPER/"prompt-counts.tex").write_text("\n".join(lines)+"\n")


def selftest():
    assert support([[1,1,0,0],[0,0,1,1]])==dict(each=[0,0],best=0,within=0,cell=1,sets=1)
    z=support([[1]*4+[0]*4,[0]*4+[1]*4])
    assert z["best"]==1 and z["within"]==z["cell"]==2


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step",choices=("standard","long","check"))
    args=cli.parse_args()
    selftest()
    if args.step=="standard":
        z={f"{b}-{a}-{t}":run(b,a,t) for b,a,t in product(SIZES,NAMES,SEEDS)}
        commit(ROOT/"standard.json",z)
        for a in NAMES:
            print(a,"retained original",sum(x["same_text"] for key,x in z.items() if f"-{a}-" in key))
        table(z)
    if args.step=="long":
        z={f"{b}-{a}":run(b,a,27,True) for b,a in product(SIZES,long_optimizer.ALGOS)}
        commit(ROOT/"long.json",z)
