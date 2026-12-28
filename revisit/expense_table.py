"""Budget, token and hardware accounting. Distinguish simulation from clocks."""
import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

from drsi.time_audit import FILES, COHORT
from . import expenditure, timing
from .baselines import ROOT, OPTIMIZERS
from .engine import identity
from .seal import read, finished
from .search import SEEDS, SIZES, LIMIT

PAPER = Path("docs/paper/revisit")
LABELS = {
    "evidence-paired":"Linked search", "evidence-hidden":"Hidden links",
    "single":"Single round", "prompt-paired":"Prompt search",
    "gepa":"GEPA", "ace":"ACE", "experience":"Experience",
    "sft":"SFT menu", "grpo":"GRPO menu", "ppo":"PPO menu",
    "sft-fused":"SFT local", "grpo-fused":"GRPO local",
    "sft-target":"SFT binary", "grpo-target":"GRPO binary",
}
LATENCY = dict(base="Raw",rules="Program",key_numbers="Numbered",
               canonical="Canonical",symmetric="Symmetric",paired="Linked",hidden="Hidden",
               sft="SFT",grpo="GRPO",ppo="PPO")


def collect(item, name, size):
    all_rows = []
    for t in (SEEDS if name!="single" else [None]):
        key = f"{name}-{t}" if t else name
        if name in COHORT:
            arm, sep, sub = name.partition("-")
            uid = f"{arm}-{size}-{t}{sep}{sub}"
            if uid not in item["training"]:
                return []
            r = item["training"][uid]
            d = r["sampled"] | {"feedback":r["feedback"]}
            seconds = r["seconds"]
        elif name in OPTIMIZERS:
            r = item["external"][key]
            d, seconds = r["logical"],r["elapsed"]
        else:
            r = item["search"][key]
            d, seconds = r["logical"],None
        assert d["feedback"]<=LIMIT and d["input"]>=d["calls"] and d["output"]>0
        all_rows.append(dict(f=d["feedback"],i=d["input"]/1e6,o=d["output"]/1e3,
                             h=seconds/3600 if seconds is not None else None))
    return all_rows


def row(rows):
    vals=[f"{mean(x[k] for x in rows):.{p}f}" for k,p in zip(("f","i","o"),(0,2,1),strict=True)]
    h = "--" if rows[0]["h"] is None else f"{mean(x['h'] for x in rows):.3f}"
    return vals+[h]


def cap_counts(b, name):
    role, cap = {"gepa":("reflection",650),"ace":("reflector",360)}[name]
    summary = Counter()
    for t in SEEDS:
        r=read(ROOT/str(b)/f"{name}-{t}"/"result.json")
        for v in r["ledger"]:
            if v["role"]==role:
                assert v["output"]<=v["n"]*cap
                summary.update({k:v[k] for k in ("n","incomplete","clipped","output")})
    assert 0<summary["incomplete"]<=summary["n"] and not summary["clipped"]
    return f"{summary['incomplete']:,}/{summary['n']:,}"


def latency(b,method):
    full=read(timing.FOLDER/f"{b}.json")
    keys=[method] if method in full else [f"{method}-{t}" for t in SEEDS]
    indices=timing.choose()
    observations=[]
    failed=0
    for label in keys:
        data=read(timing.FOLDER/str(b)/f"{label}.json")
        assert data["implementation"]==identity("revisit/timing.py")
        assert [r["id"] for r in data["obs"]]==indices
        assert timing.summary(data["obs"])==full[label]
        failed+=sum(not r["flushed"] for r in data["obs"])
        observations.append(full[label])
    vals=[mean(o[k][j] for o in observations) for k,j in [("calls",0),("tokens",0),("ms",0),("ms",1)]]
    return [f"{x:.{p}f}" for x,p in zip(vals,(1,0,2,2),strict=True)],failed,len(indices)*len(keys)


def tabular(title, headings, records):
    lines=[r"\begin{table*}[t]\centering\small",
           r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
           r"\toprule & \multicolumn{4}{c}{4B} & \multicolumn{4}{c}{8B}\\",
           r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
           title+2*(" & "+headings)+r"\\",r"\midrule"]
    for fields in records:
        if not fields:
            lines.append(r"\addlinespace[3pt]")
        else:
            assert len(fields)==9
            lines.append(" & ".join(fields)+r"\\")
    return "\n".join(lines+[r"\bottomrule\end{tabular*}"])


def report(split):
    final=split=="test"
    if final:
        assert all(finished(b) for b in SIZES)
    items={b:read(expenditure.HERE/split/f"{b}.json") for b in SIZES}
    lines=[]
    for name,label in LABELS.items():
        cells=[collect(items[b],name,b) for b in SIZES]
        if not all(cells):
            assert not final
            continue
        if name in ("gepa","sft","sft-fused","sft-target"):
            lines.append(None)
        lines.append([label]+row(cells[0])+row(cells[1]))
    s=tabular("Training policy","Feedback & In (M) & Out (k) & Hours",lines)
    s+=r"""
\caption{Mean per run on seeds 27, 37 and 47. Single round is deterministic. Token counts cover model requests during selection or the scored collection of training actions. One million input tokens and one thousand output tokens are denoted by M and k. Hours measure the external optimizer including its local model requests, or the trainer itself for adapter runs. Cached search has no independent end-to-end GPU timing.}
\label{tab:fit-bill}\end{table*}
"""
    caps=[cap_counts(b,n) for n,b in product(("ace","gepa"),SIZES)]
    s+=r"""
\paragraph{Where do the tokens go?}
Table~\ref{tab:fit-bill} counts a repeated action or passage every time the algorithm needs it. An evidence reader may call the model several times before receiving one score. The bank of passage readings is shared across searches. Prompt optimization includes all private calls for reflection and revision. Searches have a budget ceiling and can stop early. We did not spend unused scores on new restarts.

For supervised training we count inputs used to draw candidates, including rejected examples. The same logits can supply several samples. For online learning we count the inputs and outputs of all scored rollouts. These counts exclude gradient computation, repeated passes on accepted examples, and extra passes through reference policies or value heads. They measure exposure and cannot be converted directly to hardware time.

\paragraph{Did reflection finish?}
"""
    s+=rf"""ACE reaches its 360-token limit on {caps[0]} private reflections at 4B and {caps[1]} at 8B. GEPA reaches its 650-token limit on {caps[2]} and {caps[3]}. No reflection input requires truncation. A partial reflection can still inform an update, but a missing instruction or a broken structured response could penalize these baselines. The ranking applies to the specified budgets and interfaces.
"""
    if final:
        clock=read(FILES/"finished-training.json")["total"]
        assert clock["n"]==42
        s+=rf"""
\paragraph{{How much time is shared?}}
The 42 adapter runs in Table~\ref{{tab:fit-bill}} record {clock['trained']/3600:.2f} trainer hours. From launch to completion the same processes span {clock['summed']/3600:.2f} hours summed separately or {clock['union']/3600:.2f} H100 hours after taking the union of their intervals on each physical card. This excludes separate preprocessing, inference and all diagnostic runs. Sharing a card with other work can increase elapsed time.
"""
        failures=observed=0
        table=[]
        for key,label in LATENCY.items():
            cells=[label]
            for b in SIZES:
                vals,miss,n=latency(b,key)
                failures+=miss
                observed+=n
                cells.extend(vals)
            table.append(cells)
        s+="\n"+tabular("Policy","Calls & Tokens & p50 & p95",table)
        s+=rf"""
\caption{{Single-input decision time in milliseconds for 32 development interviews, one per account type and status. We use three warm-ups, then reset the prefix and parsing caches before each input. The engine reported {failures} unsuccessful prefix resets in {observed:,} measurements. Calls and input plus output tokens are medians. For policies with multiple seeds we report the mean of the three per-seed summaries. Model loading and the final summary are excluded.}}
\label{{tab:fit-latency}}\end{{table*}}
"""
    (PAPER/"expense-values.tex").write_text(s)
    print(split,len([z for z in lines if z]),caps)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("dev","test"))
    report(parser.parse_args().part)
