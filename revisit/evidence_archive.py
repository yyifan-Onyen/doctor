"""Export an anonymous CPU reconstruction of the main comparison to local RAID."""
import argparse
import ast
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from . import local_vote as lv, main_result as display, measure, policy, seal
from .engine import RUN, cached, checksum
from .make import load
from .record import LETTERS
from .search import SEEDS, SIZES

ROOT=Path(os.environ["OUT"])/"replication"
HERE=Path("revisit")
PROHIBITED=re.compile(r"(?:/home/|/raid/|PARTNERS/|/tmp/|CAMCA/|localhost:|[a-z0-9_.-]+@[a-z0-9.-]+\.[a-z]{2,})",re.I)


def text(name):
    return (HERE/(name+".py")).read_text()


def functions(name,members):
    src=text(name)
    pieces=[]
    for node in ast.parse(src).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in members:
            start=min([node.lineno]+[d.lineno for d in node.decorator_list])
            pieces.append("\n".join(src.splitlines()[start-1:node.end_lineno]))
    assert len(pieces)==len(members)
    return "\n\n".join(pieces)+"\n"


def sources():
    # Keep the algorithm bodies from the experimental run. Provide only
    # local lookups for logits and labels and catch fitted models in memory.
    d={"__init__":""}
    d["engine"]='''import hashlib,json,gzip
from pathlib import Path
from functools import lru_cache
RUN = Path(__file__).resolve().parent.parent / "data"

@lru_cache(None)
def fetch(stem):
    return json.loads(gzip.decompress((RUN/(stem+".json.gz")).read_bytes()))

def cached(size,part,name):
    scores=fetch("columns-"+str(size)+"-"+part)[name]
    return [{"text":v} if name=="end" else {"score":v} for v in scores]

'''+functions("engine",("choose","checksum"))
    d["make"]='''from .engine import fetch

def load(part):
    return fetch("episodes-"+part)
'''
    d["infer"]="from hashlib import sha256\n\n"+functions("infer",("key",))
    d["seal"]='''saved = {}

def commit(path,row):
    assert path not in saved
    saved[path]=row
'''
    for s in ["record","policy","contrast_terms","experts","strong_rules"]:
        d[s]=text(s)
    d["heuristics"]=text("heuristics").split("def decide(")[0]
    d["search"]=text("search").split("def save(")[0].replace("RUN,atomic,checksum","RUN,checksum")
    d["measure"]='''from collections import Counter
from math import ceil
import statistics
import numpy as np
from .search import SEEDS
from .record import LETTERS,grade

'''+functions("fixed",("completions",))+"\n"+functions("measure",("summarize","inference","compare","holm"))
    d["aggregate"]='''from functools import lru_cache
import numpy as np
from scipy.special import expit,logsumexp
from . import policy
from .record import public
from .make import load
VIEWS=policy.SYMMETRIC[0]

'''+functions("aggregate",("loss","direction","columns"))
    d["efficient"]=text("efficient").split("def path(")[0]
    d["local_vote"]=text("local_vote").split("def report(")[0]
    for s in ("local_vote","efficient"):
        d[s]=d[s].replace("cached, checksum, identity","cached, checksum")
        d[s]=d[s].replace("from .seal import commit, finished, read as stored\n","")
    return {f"evidence/{s}.py":body.rstrip()+"\n" for s,body in d.items()}|{"replay.py":text("offline")}


def results(b,part):
    rows=load(part)
    by_name=dict(display.read_baselines(b,part))
    manifest=RUN/"analysis"/part/str(b)/"primary.json"
    allrows={}
    for name in (*display.SHORT,"local/conditional-joint"):
        if name not in by_name:
            assert part=="dev" and name=="ppo",name
            continue
        allrows[name]=[]
        for idx,d in enumerate(by_name[name]):
            means,joint=display.normalized(d,part,len(rows)//4)
            r=dict(means=means,joint="".join(str(int(x)) for x in joint))
            if name.startswith("local/"):
                kind,goal=name.split("/")[1].split("-")
                r.update(fit=seal.read(lv.filename(b,kind,goal,SEEDS[idx])),actions=d["actions"])
                assert r["fit"]["accepted"]
            else:
                assert len(d["decisions"])==len(rows)
                r["letters"]="".join(LETTERS[x] if 0<=x<len(LETTERS) else "-" for x in d["decisions"])
            allrows[name].append(r)
    records={"single":seal.read(RUN/"search"/str(b)/"single.json")}
    for t in SEEDS:
        for tag in ("paired","hidden"):
            k=tag+"-"+str(t)
            records[k]=seal.read(RUN/"search"/str(b)/("evidence-"+k+".json"))
    return dict(search=records,trials=allrows,display=list(allrows),comparison=seal.read(manifest))


def document(part,n):
    kind="Development" if part=="dev" else "Evaluation"
    return f"""# Last Question

{kind} reconstruction with {n:,} fictional sources, four separate interviews per source and two model sizes.

## Running the checks

Use Python 3.11 with NumPy 2.3.5 and SciPy 1.17.1. From this directory run

    python -I -B replay.py
    python -I -B replay.py --refit

Both commands work offline using a CPU. The first replays all 14 searches from
the stored two-choice log scores and evaluates the archived window coefficients.
The second additionally refits both window designs under both losses. This checks
the sampled training rows, the binary feedback receipts, accepted changes, all
individual decisions and the aggregate estimates. The script sets the common
BLAS thread counts to one before importing NumPy. Small differences in floating
point libraries can affect the fitted coefficients.

## Interpretation

The linked and turn searches have the same proposals and ranking inputs at the
first round. They may diverge afterwards. They use the same external approval
rule. The starting reader uses two passages. Each view produces a signed score.
The sign of their product chooses the object. A legal operation for each object
is determined from the first-look evidence. The search never receives a label
for either intermediate decision. Replaying this code makes no new model calls.

The following measures share a fixed menu and frozen terminal reader. Four counts
sources with all four actions right. Full further requires correct endings.
Turn is individual accuracy. Unsp. counts initial unsupported closures. Final
assesses unsupported closures after the fixed continuation. The script includes
the primary paired-sample analysis with 10,000 source resamples, sign flips and
Holm correction by size. Tests on development data are exploratory. A point
lead on these synthetic inputs cannot establish performance in clinical use.

## Contents

* data/episodes-*.json.gz contains the synthetic fitting, screening, confirmation
  and {part} interviews. The source numbers are consecutive within each split.
  The input to the reader is restricted to opening, response and options.
  Truth and ids specify the reference and the menu permutation. The latent
  action number is twice the operation plus the item number in opening order.
  Operations are request, close unknown, close with a stated reason.
* data/columns-*.json.gz contains the two option log probabilities per
  view in episode order. The terminal column records the letter for each
  of two possible requests, with the first object first.
* data/report-*.json.gz contains selection traces, first-decision letters for
  comparators, fitted window coefficients, comparison values and checksums.
  Each sequence is ordered by source, evidence state, wording. The three
  training or search seeds are 27, 37 and 47.
* evidence/ contains the original scoring, normalization, search and fitting
  routines with a local storage adapter. The code never sends data elsewhere.
  SHA256SUMS covers the files other than the checksum list itself.

This is a numerical replication from recorded model outputs. It does not train
the language models or regenerate the synthetic text. It includes no model
weights, interview transcripts from real participants or human annotations.
"""


def export(part):
    if part=="test":
        assert all(seal.finished(b) for b in SIZES)
    package={}
    def add(name,body):
        assert name not in package and ".." not in name and not name.startswith("/")
        match=PROHIBITED.search(body)
        assert match is None,(name,match.span() if match else None)
        if name.endswith(".py"):
            compile(body,name,"exec")
        pkg=body.encode()
        package[name]=gzip.compress(pkg,compresslevel=6,mtime=0) if name.endswith(".gz") else pkg
    def data(key,obj):
        add("data/"+key+".json.gz",json.dumps(obj,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False))
    for name,body in sources().items():
        add(name,body)
    for split in ("fit","screen","confirm",part):
        rows=load(split)
        cols=("kind","level","status","passage","opening","response","options","truth",
              "variant","world","items","purposes","ids")
        records=[{k:row[k] for k in cols}|{"source":j//4} for j,row in enumerate(rows)]
        data("episodes-"+split,records)
        for b in SIZES:
            signals={}
            for spec in policy.ALL_VIEWS:
                tag=policy.tag(*spec)
                signals[tag]=[z["score"] for z in cached(b,split,tag)]
                assert len(signals[tag])==len(records)
            if split==part:
                signals["end"]=[z["text"] for z in cached(b,split,"end")]
                assert len(signals["end"])==2*len(records)
            data(f"columns-{b}-{split}",signals)
    p=[]
    for b in SIZES:
        report=results(b,part)
        p.append(report["comparison"]["joint"]["p"])
        data(f"report-{b}",report)
    n=len(load(part))//4
    data("scope",dict(split=part,n=n,holm=dict(zip(map(str,SIZES),measure.holm(p),strict=True))))
    add("README.md",document(part,n))
    add("requirements.txt","numpy==2.3.5\nscipy==1.17.1\n")
    add("SHA256SUMS","".join(hashlib.sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(package.items())))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w") as z:
        for k,v in sorted(package.items()):
            zi=zipfile.ZipInfo("LastQuestion/"+k,(2026,1,1,0,0,0))
            zi.create_system=3
            zi.external_attr=0o100644<<16
            z.writestr(zi,v,compress_type=zipfile.ZIP_DEFLATED)
    content=buf.getvalue()
    stamp=hashlib.sha256(content).hexdigest()
    folder=ROOT/part/stamp
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/"LastQuestion-analysis.zip"
    if not target.exists():
        with target.open("xb") as f:
            f.write(content)
    assert target.read_bytes()==content
    print(target,len(content),len(package),flush=True)
    dest=folder/f"verify-{os.getpid()}"
    dest.mkdir(exist_ok=False)
    with zipfile.ZipFile(target) as z:
        assert not z.testzip()
        z.extractall(dest)
    return dest/"LastQuestion"


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=("dev","test"))
    cli.add_argument("--refit",action="store_true")
    args=cli.parse_args()
    out=export(args.part)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONPATH="")
    cmd=[sys.executable,"-I","-B","replay.py"]
    if args.refit:
        cmd.append("--refit")
    subprocess.run(cmd,env=env,cwd=out,check=True)
