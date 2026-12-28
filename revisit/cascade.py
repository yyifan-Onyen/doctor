"""A partial decision list before a fixed language reader.

The grader labels the two-action problem through a single paid decision.
Learn a maximal error-free training prefix. Defer unclassified turns to
the same fitted local mixture. No model weights change in this follow-up.
"""
import argparse
from collections import Counter
from dataclasses import asdict,dataclass
from statistics import mean

import numpy as np

from . import local_vote as lv, qualified as bank, pure_prefix as alg, seal
from .engine import RUN, cached, checksum, identity
from .measure import summarize, inference
from .record import public, read
from .search import SEEDS, audit, eligible

ROOT=RUN/"partial-cascade"
TYPES=("full","prior")
ORDERS=("linked","single","unanimous","certain")
NAMES=tuple(f"{f}-{o}" for f in TYPES for o in ORDERS)
MINIMUM=8


def table(episodes):
    values=[]
    for r,x in zip(episodes.block.rows,episodes.block.obs,strict=True):
        text=read(public(r))
        if x.numeric is not None:
            values.append((None,)*len(bank.NAMES))
        else:
            values.append(bank.observe(text))
    return values


@dataclass
class Prefix:
    rules: tuple
    columns: tuple
    linked: tuple
    single: tuple
    coverage: int
    n: int
    sources: int

    def __post_init__(self):
        self.engine=alg.Family(self.rules)
        assert self.coverage==self.engine.total.bit_count()
        for j,col in enumerate(self.columns):
            assert self.rules[j].name==bank.NAMES[col]

    def read(self,vector):
        outcomes=tuple(vector[i] for i in self.columns)
        def first(path):
            return next((outcomes[j] for j in path if outcomes[j] is not None),None)
        both=self.engine.results(outcomes)
        linked,single=first(self.linked),first(self.single)
        assert {linked,single}<=both
        certified=next(iter(both)) if len(both)==1 else None
        emit=set(outcomes)-{None}
        raw=next(iter(emit)) if len(emit)==1 else None
        if certified is not None:
            assert linked==single==certified
        mode="opposed" if {0,1}<=both else (
            "optional" if len(both)>1 else ("always-late" if None in both else "same"))
        return dict(linked=linked,single=single,unanimous=raw,certain=certified),mode

    def export(self):
        return dict(rules=[asdict(r) for r in self.rules],columns=list(self.columns),linked=list(self.linked),
                    single=list(self.single),coverage=self.coverage,n=self.n,sources=self.sources)

    @classmethod
    def from_doc(cls,d):
        return cls(tuple(alg.Rule(**r) for r in d["rules"]),tuple(d["columns"]),
                   tuple(d["linked"]),tuple(d["single"]),d["coverage"],d["n"],d["sources"])


def teacher(train,ledger):
    ratings=train.paid(train.reference(),"fit",ledger)
    return [int(x.truth(bit)<0) for x,bit in zip(train.block.obs,ratings.hit,strict=True)]


def construct(vectors,labels,sample,scope):
    assert scope in TYPES
    assert len(sample)==len(set(sample))==256
    chosen=[4*i+j for i in sample for j in range(4)]
    rules=[]
    columns=[]
    for c,name in enumerate(bank.NAMES):
        if scope=="prior" and not name.startswith(("mention-","contrast-")):
            continue
        right,wrong=0,0
        for i,k in enumerate(chosen):
            y=vectors[k][c]
            if y is not None:
                if y==labels[k]:
                    right|=1<<i
                else:
                    wrong|=1<<i
        if (right|wrong).bit_count()>=MINIMUM:
            columns.append(c)
            rules.append(alg.Rule(name,right,wrong))
    union=alg.closure(rules)
    n=len(chosen)
    count=sum((union>>i)&15==15 for i in range(0,n,4))
    obj=Prefix(tuple(rules),tuple(columns),alg.greedy(rules,"linked"),alg.greedy(rules,"single"),
               union.bit_count(),n,count)
    assert obj==Prefix.from_doc(obj.export())
    for i,k in enumerate(chosen):
        outcomes,status=obj.read(vectors[k])
        assert status==("same" if union&(1<<i) else "always-late")
        for order in ("linked","single","certain"):
            assert outcomes[order]==(labels[k] if union&(1<<i) else None)
    return obj


def sample_for(b,t,initial):
    d=seal.read(lv.filename(b,"constant","joint",t))
    assert d["seed"]==t and d["size"]==b and d["ledger"][0]==initial
    return d


def preview(b):
    train=lv.Cases.init(b,"fit")
    hist=[]
    target=teacher(train,hist)
    rows=table(train)
    for t in SEEDS:
        sample=sample_for(b,t,hist[0])["sample"]
        for scope in TYPES:
            obj=construct(rows,target,sample,scope)
            print(b,t,scope,len(obj.columns),obj.coverage,obj.sources)
            if t==SEEDS[0]:
                print("linked",[obj.rules[j].name for j in obj.linked])
                print("single",[obj.rules[j].name for j in obj.single])


def predict(books,data,features,fixed):
    base,calls,_=features.predict(fixed)
    kinds=table(data)
    result={}
    for scope,obj in books.items():
        lookup=[obj.read(x) for x in kinds]
        for o in ORDERS:
            choices=[]
            used=[]
            status=[]
            for k,x in enumerate(data.block.obs):
                opinion,mode=lookup[k]
                current=opinion[o]
                if x.numeric is not None:
                    assert current is None and calls[k]==0
                    status.append("numeric")
                else:
                    status.append(mode)
                choices.append(base[k] if current is None else x.select(current))
                used.append(calls[k] if current is None else 0)
            result[scope+"-"+o]=dict(choices=choices,calls=used,states=status,
                        early=[x[0][o] is not None for x in lookup],base=base)
    assert tuple(result)==NAMES
    return result


def specification():
    programs=("cascade","qualified","attachment","pure_prefix","local_vote","aggregate","experts",
              "contrast_terms","strong_rules","record","efficient","measure","search")
    return dict(
        files={s:identity("revisit/"+s+".py") for s in programs},
        fixed={f"{b}/{t}":identity(lv.filename(b,"constant","joint",t)) for b in (4,8) for t in SEEDS},
        primary="full-certain", comparator="local/constant-joint", secondary=list(NAMES),
        metrics=["joint","full","unsupported","calls","covered","wrong","change"],
        rationale="Exploratory after seeing dev errors and fit indicators, before seeing any test columns.",
        screening="Separate proposal against the original reference, not a second round of the earlier update.",
        sample="Reuse the prior 256-source sample per seed, preserve the arithmetic shortcut. "
               "The learner observes one action reward per fitting turn. Same fallback as fixed mixture.",
        objective="Reduce the number of neural account readings, and audit changes in joint success and harms. "
                  "Report all proposals and the policy after confirmation for both model sizes.",
        labels=list(bank.NAMES),minimum=MINIMUM,
        extras="Within-family earliness, full results by kind, single versus linked, 16-turn equivariance, "
               "identical outcome check of direct inference and shortcut, source resampling."
    )


def protocol(mode):
    doc=specification()
    file=ROOT/"plan.json"
    if mode=="register":
        if not file.exists():
            assert not any((RUN/"columns"/str(b)/"test").exists() for b in (4,8))
        seal.commit(file,doc)
    assert seal.read(file)==doc
    return checksum(doc)


def filename(b,t):
    return ROOT/"rules"/f"size-{b}-trial-{t}.json"


def fit(b,signature):
    train=lv.Cases.init(b,"fit")
    ledger=[]
    labels=teacher(train,ledger)
    fit_votes=table(train)
    gates=[]
    for part in ("screen","confirm"):
        points=lv.Cases.init(b,part)
        gates.append((part,points,lv.Features.build(points,train)))
    for t in SEEDS:
        fixed=sample_for(b,t,ledger[0])
        books={f:construct(fit_votes,labels,fixed["sample"],f) for f in TYPES}
        record={k:dict(ledger=ledger.copy()) for k in NAMES}
        for name,bundle,features in gates:
            decisions=predict(books,bundle,features,fixed)
            for k,rec in record.items():
                h=rec["ledger"]
                before=bundle.paid(bundle.reference(),name,h)
                after=bundle.paid(decisions[k]["choices"],name,h)
                rec[name]=eligible(before,after) if name=="screen" else audit(before,after)
        for k,q in record.items():
            assert sum(x["n"] for x in q["ledger"])==9472
            q["accept"]=bool(q["screen"] and q["confirm"]["accepted"])
        state=dict(run=signature,b=b,trial=t,records=record,
                   lists={k:v.export() for k,v in books.items()})
        seal.commit(filename(b,t),state)
        print("confirmation",b,t,[(k,q["confirm"]["net"],q["confirm"]["breaks"],q["accept"])
                                 for k,q in record.items()],flush=True)


def initial(b,t,signature):
    trained=seal.read(filename(b,t))
    assert (trained["b"],trained["trial"],trained["run"])==(b,t,signature)
    return trained["records"],{k:Prefix.from_doc(v) for k,v in trained["lists"].items()}


def score(data,post,record):
    acts=record["choices"]
    rows=summarize(data.block.rows,acts,post)
    turns=len(acts)
    groups=rows["groups"]
    assert len(groups)*4==turns
    assert all(r["flips_item"]==1 for r in groups)
    changed=0
    early=0
    wrong=0
    states=Counter()
    for i,(row,act) in enumerate(zip(data.block.rows,acts,strict=True)):
        state=record["states"][i]
        states[state]+=1
        if record["early"][i]:
            early+=1
            wrong+=int(not lv.grade(row,act)["hit"])
            changed+=int(act!=record["base"][i])
        else:
            assert record["base"][i]==act
    cols={f:[g[f] for g in groups] for f in ("joint","full","hit","unsupported")}
    cols["calls"]=[mean(record["calls"][4*i:4*i+4]) for i in range(len(groups))]
    cols["coverage"]=[mean(record["early"][4*i:4*i+4]) for i in range(len(groups))]
    assert mean(cols["calls"])==mean(record["calls"])
    return dict(outcomes=cols,nums={k:mean(v) for k,v in cols.items()},early=early,errors=wrong,
                changed=changed,states=dict(states),actions=checksum(acts))


def report(b,part,signature):
    if part=="test":
        assert seal.finished(b)
    data=lv.Cases.init(b,part)
    train=lv.Cases.init(b,"fit")
    features=lv.Features.build(data,train)
    post=cached(b,part,"end")
    previous=seal.read(lv.ROOT/part/f"{b}.json")["rows"]
    base,cost,_=data.block.evaluate(None)
    assert checksum(base)==previous["reference"]["actions"]
    raw={m:[] for m in NAMES}
    current={"fixed":[],"reference":[]}
    current.update({k:[] for k in NAMES})
    counts={}
    for j,t in enumerate(SEEDS):
        fixed=seal.read(lv.filename(b,"constant","joint",t))
        checks,books=initial(b,t,signature)
        assert fixed["accepted"]
        replay,n,_=features.predict(fixed)
        assert checksum(replay)==previous["constant-joint"][j]["raw"]["actions"]
        weights=predict(books,data,features,fixed)
        counts[t]={scope:dict(fitting=obj.coverage,sources=obj.sources,
                      linked=[obj.rules[j].name for j in obj.linked],
                      single=[obj.rules[j].name for j in obj.single]) for scope,obj in books.items()}
        def unchanged(actions,calls):
            return score(data,post,dict(choices=actions,base=actions,calls=calls,
                                       early=[False]*len(actions),states=["base"]*len(actions)))
        current["fixed"].append(unchanged(replay,n))
        ref=unchanged(base,cost)
        current["reference"].append(ref)
        for k in NAMES:
            v=weights[k]
            assert all(c<=s for c,s in zip(v["calls"],n,strict=True))
            z=score(data,post,v)
            z.update(accepted=checks[k]["accept"])
            raw[k].append(z)
            current[k].append(z if checks[k]["accept"] else ref)
    def diff(k,h):
        out={}
        for metric in ("joint","full","hit","unsupported","coverage","calls"):
            x=np.array([np.subtract(v["outcomes"][metric],w["outcomes"][metric])
                    for v,w in zip(current[k],current[h],strict=True)])
            out[metric]=inference(x.mean(axis=0),safety=metric=="unsupported")
            out[metric]["deltas"]=x.mean(axis=1).tolist()
        z,w=current[k],current[h]
        ts=[]
        for a,g in zip(z,w,strict=True):
            pair=Counter(zip(a["outcomes"]["joint"],g["outcomes"]["joint"],strict=True))
            ts.append([pair[1,0],pair[0,1]])
        out["transitions"]=ts
        return out
    delta={k:diff(k,"fixed") for k in NAMES}
    delta["order"]=diff("full-linked","full-single")
    delta["new"]=diff("full-certain","prior-certain")
    data_out=dict(part=part,b=b,trial=list(SEEDS),raw=raw,policies=current,contrast=delta,
                  counts={str(t):c for t,c in counts.items()},run=signature)
    seal.commit(ROOT/part/f"{b}.json",data_out)
    for k,v in current.items():
        print(part,b,k,*(round(mean(z["nums"][m] for z in v)*factor,3) for m,factor in (
            ("joint",100),("full",100),("unsupported",100),("calls",1),("coverage",100))),
              [u["errors"] for u in v],flush=True)
    print("changes",delta["full-certain"]["joint"],delta["full-certain"]["transitions"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["preview","check","register","fit","dev","test"])
    p.add_argument("--sizes",nargs="+",type=int,choices=(4,8),default=[4,8])
    a=p.parse_args()
    if a.action=="preview":
        for size in a.sizes:
            preview(size)
    elif a.action=="check":
        alg.check()
        bank.check()
    else:
        digest=protocol(a.action)
        print(digest,flush=True)
        for size in a.sizes:
            if a.action=="fit":
                fit(size,digest)
            if a.action in ("dev","test"):
                report(size,a.action,digest)
