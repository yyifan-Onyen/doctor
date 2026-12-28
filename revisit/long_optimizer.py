"""Fixed-seed sensitivity to the length of a private self-critique.

The benchmark, primary optimizers and development choices stay frozen.
This diagnostic has its own registry, ledger and evaluation namespace.
"""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from time import monotonic

from . import baselines, playbook
from .engine import RUN, Engine, cached, checksum, column, identity
from .expenditure import usage
from .infer import key
from .make import load
from .measure import compare, summarize
from .record import LETTERS, public
from .seal import attest, commit, finished, read

HERE=RUN/"critique-length"
ALGOS=("ace","gepa")
TRIAL=27
ROLES={"reflector":360,"reflection":650}
CAP=1536
WINDOW=24576


def source(b,name):
    assert name in ALGOS and b in (4,8)
    return baselines.ROOT/str(b)/f"{name}-{TRIAL}"/"result.json"


def plan():
    vendor=Path("hrsi/baselines/vendor")
    files=[p for a in ALGOS for p in (vendor/a).rglob("*.py")]
    files.extend(Path(p) for p in (
        "revisit/long_optimizer.py","drsi/long_optimizer.sh","revisit/baselines.py",
        "revisit/engine.py","revisit/playbook.py","revisit/expenditure.py",
        "revisit/measure.py","revisit/record.py","revisit/policy.py","drsi/chat.py",
        "hrsi/baselines/ace_row.py","hrsi/baselines/gepa_row.py"))
    assert len(files)>20 and TRIAL==min(baselines.SEEDS)
    return dict(seed=TRIAL,original_caps=ROLES,cap=CAP,window=WINDOW,menu=2048,
                input={f"{b}-{a}":identity(source(b,a)) for b,a in product((4,8),ALGOS)},
                models={str(b):identity(attest(b)) for b in (4,8)},
                programs={str(f):identity(f) for f in sorted(files)},
                question="How much does the first matched-seed result depend on private output length?",
                contrasts=["joint","full","hit","unsupported"],primary=False,
                guard="Release separate predictions only after completion at this size.")


def verify(create=False):
    f=HERE/"protocol.json"
    if create and not f.exists():
        assert not any((RUN/"columns").glob("*/test*/*.jsonl"))
        assert not any((RUN/"columns").glob("*/longopt-*/*.jsonl"))
        commit(f,plan())
    value=checksum(plan())
    assert checksum(read(f))==value
    return value


class Longer(baselines.Trial):
    def __init__(self,engine,algo):
        super().__init__(engine,algo,TRIAL)
        self.tag=f"longopt-{algo}-{TRIAL}"
        self.where=HERE/str(self.b)/self.tag
        self.where.mkdir(parents=True,exist_ok=True)

    def infer(self,texts,role,alphabet,cap,temp,charge=0):
        if role in ROLES:
            assert alphabet is None and cap==ROLES[role]
            cap=CAP
        return super().infer(texts,role,alphabet,cap,temp,charge)


def train(engine,name,ticket):
    t=Longer(engine,name)
    f=t.where/"result.json"
    if not f.exists():
        started=monotonic()
        r={"ace":playbook.ace_run,"gepa":baselines.gepa_run}[name](t)
        assert t.feedback<=baselines.LIMIT and t.safe(r["note"])
        commit(f,r|dict(protocol=ticket,algo=name,seed=TRIAL,ledger=t.ledger,
                        elapsed=monotonic()-started,feedback=t.feedback))
    obj=read(f)
    assert obj["protocol"]==ticket and obj["algo"]==name and obj["seed"]==TRIAL
    assert obj["feedback"]<=baselines.LIMIT and t.safe(obj["note"])
    print(name,engine.b,obj["index"],obj["feedback"],obj["screen"],flush=True)
    return f


def audit(b,data,tag):
    tally=Counter()
    byrole={}
    for row in data["ledger"]:
        seq=cached(b,tag,row["tag"])
        meta=read(column(b,tag,row["tag"]).with_suffix(".json"))
        assert row["digest"]==meta["digest"] and row["n"]==len(seq)
        total=usage(seq)
        assert all(total[k]==row[k] for k in ["input","output"])
        assert row["incomplete"]==sum(s["finish"]=="length" for s in seq)
        if row["role"] in ROLES:
            assert meta["limit"]==(CAP if tag.startswith("longopt-") else ROLES[row["role"]])
        total.update({k:row[k] for k in ("incomplete","clipped","feedback")})
        tally.update(total)
        byrole.setdefault(row["role"],Counter()).update(total)
    assert tally["feedback"]==data["feedback"]<=baselines.LIMIT
    return dict(roles={k:dict(v) for k,v in byrole.items()},all=dict(tally),
                elapsed=data["elapsed"],screen=data["screen"],index=data["index"])


def evaluate(engine,name,part,fit,ticket):
    b=engine.b
    stem=f"{name}-{TRIAL}"
    f=HERE/str(b)/part/(stem+".json")
    rows=load(part)
    common=cached(b,part,"end")
    prompts=baselines.prompts(list(map(public,rows)),name,read(fit)["note"])
    meta=dict(fit=identity(fit),prompts=checksum(prompts),protocol=ticket,
              standard=identity(column(b,part,stem)),closer=identity(column(b,part,"end")))
    if not f.exists():
        seen={}
        for i in range(0,len(prompts),512):
            batch=[(p,key("inference",0,p)) for p in dict.fromkeys(prompts[i:i+512]) if p not in seen]
            if batch:
                for (p,_),z in zip(batch,engine.gen(batch,LETTERS),strict=True):
                    assert z["finish"]=="menu" and z["output"]==1 and z["input"]<2048
                    seen[p]=z
        commit(f,dict(meta=meta,replies=[seen[p] for p in prompts]))
    rec=read(f)
    assert rec["meta"]==meta and len(rec["replies"])==len(rows)
    methods={"usual":cached(b,part,stem),"long":rec["replies"]}
    out={k:summarize(rows,[LETTERS.index(a["text"]) for a in replies],common) for k,replies in methods.items()}
    dif={k:compare(out,"long","usual",k,trials=[TRIAL]) for k in plan()["contrasts"]}
    summary=dict(meta=meta,reply=identity(f),contrast=dif,score={k:z["means"] for k,z in out.items()})
    commit(f.with_name(stem+"-stats.json"),summary)
    print(name,part,b,"joint",*[out[m]["means"]["joint"] for m in methods],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("register","cost","run","check"))
    p.add_argument("size",type=int,nargs="?",choices=(4,8))
    a=p.parse_args()
    ticket=verify(a.action=="register")
    print("Critique length",ticket,flush=True)
    if a.action=="cost":
        for b,name in product((4,8),ALGOS):
            obj=audit(b,read(source(b,name)),f"opt-{name}-{TRIAL}")
            commit(HERE/str(b)/f"{name}-standard.json",obj)
            for role in ROLES:
                if role in obj["roles"]:
                    print(b,name,obj["roles"][role],flush=True)
    if a.action=="run":
        from drsi.scope import validate
        validate()
        assert a.size and finished(a.size)
        engine=Engine(a.size,window=WINDOW)
        for name in ALGOS:
            f=train(engine,name,ticket)
            cost=audit(a.size,read(f),f"longopt-{name}-{TRIAL}")
            commit(HERE/str(a.size)/f"{name}-long.json",cost)
            for part in ("dev","test"):
                evaluate(engine,name,part,f,ticket)


if __name__=="__main__":
    main()
