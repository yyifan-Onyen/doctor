"""Early exit for three signed frozen readings and local linguistic checks.

The optional model values are read only on demand. Exact stopping uses
the sum of remaining coefficient magnitudes. This is a replay of the
logical number of calls and does not change the runtime of the archives.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import itertools
import math
from statistics import mean

import numpy as np

from . import aggregate, contrast_terms, experts
from .engine import RUN, cached, checksum, identity
from .heuristics import mechanical
from .infer import key
from .measure import inference, summarize
from .record import grade, public, read
from .search import LIMIT, SEEDS, Outcomes, audit, eligible
from .seal import commit, finished, read as stored
from .strong_rules import comparative

ROOT = RUN / "early-exit"
FAMILIES = ("existing", "terms", "both")
OBJECTIVES = ("individual", "joint")
SCALE = 0.001
VIEWS = aggregate.VIEWS
N = len(experts.NAMES)
M = len(contrast_terms.NAMES)
assert len(VIEWS) == 3


def feature_indices(style):
    assert style in FAMILIES
    vocab = list(range(N if style=="existing" else N+M))
    return vocab, [] if style == "terms" else [N+M+i for i in range(3)]


@dataclass(frozen=True)
class Observation:
    legal: tuple
    switch: int
    numeric: int | None
    signals: tuple
    legacy: tuple
    extra: tuple

    def select(self, mark):
        return self.legal[mark ^ self.switch]

    def anchor(self):
        return self.select(self.numeric if self.numeric is not None else int((math.fsum(self.signals) or self.signals[0]) < 0))

    def features(self):
        return self.legacy + self.extra + self.signals

    def truth(self, hit):
        # Sign in the coordinate of the first named mark, deduced
        # from a paid action reward and two mutually exclusive actions.
        return (2 * hit - 1) * (1 if self.anchor() == self.select(0) else -1)


def observe(t, scores):
    e = read(t)
    legacy = tuple(map(aggregate.direction, experts.observe(e)))
    extra = tuple(map(aggregate.direction, contrast_terms.observe(e)))
    signals = tuple(scores["account", v] for v in VIEWS)
    assert all(0 < abs(a) <= 1 for a in signals)
    return Observation(e.legal(),mechanical(e),comparative(e),signals,legacy,extra)


def orientation(t,w,request):
    if t.numeric is not None:
        return t.select(t.numeric)
    values = t.legacy + t.extra
    parts = [a*b for a,b in zip(values,w[:N+M],strict=True)]
    order = sorted([j for j in range(3) if w[N+M+j] != 0], key=lambda j:(-abs(w[N+M+j]),j))
    while order:
        rest = math.fsum(abs(w[N+M+j]) for j in order)
        # Demand a strict margin. A floating-point tolerance can
        # postpone exit, never force one near a cancellation.
        if abs(math.fsum(parts)) > rest + 1e-10*(1+math.fsum(map(abs,parts))):
            break
        j = order.pop(0)
        parts.append(w[N+M+j] * request(j))
    z = math.fsum(parts)
    if z:
        return t.select(int(z < 0))
    # If the experts all abstain, use a public deterministic rule.
    # The designated local position is carried by the caller.
    return None


def predict(t,w,first):
    if w is None:
        return t.anchor(), 3 * int(t.numeric is None), 0
    seen = []
    def request(j):
        assert j not in seen
        seen.append(j)
        return t.signals[j]
    u = orientation(t,w,request)
    fallback = u is None
    if fallback:
        u = t.select(first)
    # Independently compare with a dense pass. Decoding unknown
    # values as zero would not generally certify an early exit.
    z = math.fsum(x*y for x,y in zip(t.features(),w,strict=True))
    full = t.numeric if t.numeric is not None else (int(z < 0) if z else first)
    assert t.select(full) == u
    return u,len(seen),int(fallback)


@dataclass
class Block:
    rows: list
    obs: list
    first: list

    def evaluate(self,w):
        return list(zip(*(predict(t,w,i) for t,i in zip(self.obs,self.first,strict=True)),strict=True))

    def score(self,w,phase,ledger):
        choices,calls,_ = self.evaluate(w)
        grades=[grade(r,i) for r,i in zip(self.rows,choices,strict=True)]
        result=Outcomes([x["hit"] for x in grades],[x["unsupported"] for x in grades])
        ledger.append(dict(phase=phase,n=len(choices),actions=checksum(choices),
                           calls=sum(calls),outcomes=checksum([result.hit,result.harm])))
        assert sum(z["n"] for z in ledger)<=LIMIT
        return result


def data(b,part):
    rows,turns,signals = aggregate.columns(b,part)
    return Block(rows,[observe(t,s) for t,s in zip(turns,signals,strict=True)],
                 [read(t).marker_order("account")[0] for t in turns])


def path(b,style,goal,seed):
    return ROOT/str(b)/f"{style}-{goal}-{seed}.json"


def fit_one(b,blocks,style,goal,t):
    a,c,d=blocks
    ledger=[]
    base=a.score(None,"train",ledger)
    truth=[x.truth(h) for x,h in zip(a.obs,base.hit,strict=True)]
    signed=np.asarray([o.features() for o in a.obs])*np.asarray(truth)[:,None]
    # The numeric branch never queries any reader. Exclude these rows
    # from fitting to avoid driving up weights on unused inputs.
    mask=np.asarray([o.numeric is None for o in a.obs]).reshape(-1,4)
    assert np.all(mask==mask[:,0,None])
    rng=np.random.default_rng(key("early-exit",t))
    sample=np.sort(rng.choice(len(mask),size=256,replace=False))
    which=sample[mask[sample,0]]
    index=(which[:,None]*4+np.arange(4)).ravel()
    if goal=="individual":
        index=rng.permutation(index)
    sy,ne=feature_indices(style)
    coef=aggregate.optimize(signed[index][:,sy+ne],goal=="joint",SCALE)
    w=np.zeros(N+M+3)
    w[sy+ne]=coef.pop("weights")
    coef["weights"]=w.tolist()
    original=c.score(None,"screen",ledger)
    trial=c.score(coef["weights"],"screen",ledger)
    supported=eligible(original,trial)
    old=d.score(None,"confirm",ledger)
    new=d.score(coef["weights"],"confirm",ledger)
    check=audit(old,new)
    accepted=supported and check["accepted"]
    total=sum(z["n"] for z in ledger)
    assert total==9472
    doc=dict(size=b,trial=t,style=style,goal=goal,sample=sample.tolist(),fit_sources=len(which),model=coef,
             ledger=ledger,feedback=total,screen_eligible=supported,check=check,accepted=bool(accepted))
    commit(path(b,style,goal,t),doc)
    return doc


def train(b):
    ds = [data(b,k) for k in ("fit","screen","confirm")]
    for style in FAMILIES:
        for t in SEEDS:
            a,c=(fit_one(b,ds,style,g,t) for g in OBJECTIVES)
            assert a["sample"]==c["sample"] and a["ledger"][0]==c["ledger"][0]
            print(b,style,t,*[(d["check"]["net"],d["check"]["breaks"],d["accepted"]) for d in (a,c)],flush=True)


def report(b,part):
    if part=="test":
        finished(b)
    ds=data(b,part)
    post=cached(b,part,"end")
    stats={}
    def run(model):
        choices,calls,declined=ds.evaluate(model)
        result=summarize(ds.rows,list(choices),post)
        assert all(v["flips_item"]==1 for v in result["groups"])
        return dict(means=result["means"],actions=checksum(choices),
                    groups=[{k:v[k] for k in ("joint","full","unsupported")} for v in result["groups"]],
                    calls=mean(calls),requests={str(k):z for k,z in Counter(calls).items()},fallback=sum(declined))
    origin=run(None)
    for s,g in itertools.product(FAMILIES,OBJECTIVES):
        meta=[stored(path(b,s,g,t)) for t in SEEDS]
        vv=[run(d["model"]["weights"]) for d in meta]
        gated=[r if d["accepted"] else origin for r,d in zip(vv,meta,strict=True)]
        stats[s+"-"+g]=dict(proposal=vv,approved=gated)
        print(part,b,s,g,*[(round(100*mean(r["means"]["joint"] for r in vals),2),
                         round(mean(r["calls"] for r in vals),3)) for vals in (vv,gated)],flush=True)
    comparisons={}
    for g in OBJECTIVES:
        for key2 in ("proposal","approved"):
            left=stats["both-"+g][key2]
            for term,right in (("origin",[origin]*3),("terms",stats["terms-"+g][key2]),
                               ("existing",stats["existing-"+g][key2])):
                diff=np.asarray([[x["joint"]-y["joint"] for x,y in zip(a["groups"],c["groups"],strict=True)]
                                 for a,c in zip(left,right,strict=True)])
                comparisons["-".join((g,key2,term))]=inference(diff.mean(axis=0))
    commit(ROOT/part/f"{b}.json",dict(origin=origin,results=stats,comparisons=comparisons))


def checks():
    # Verify equality for adversarial values, abstentions and variable order.
    rng=np.random.default_rng(7781)
    for _ in range(2400):
        row=Observation((2,3),int(rng.integers(2)),None,tuple(rng.uniform(-1,1,3)),
                        tuple(rng.integers(-1,2,N)),tuple(rng.integers(-1,2,M)))
        w=rng.integers(-3,4,N+M+3).tolist()
        predict(row,w,1)
        predict(row,[0]*len(w),0)
    assert contrast_terms.cues("i saw # sitting, and # standing. i went back to the one i saw seated.")[0]==0
    assert contrast_terms.cues("i saw # sitting, and # standing. i went back to the one i saw upright.")[0]==1
    print("2,400 dense comparisons, ties and lexical checks passed")


def scope():
    names=("efficient","contrast_terms","aggregate","experts","strong_rules","heuristics","policy","record","search")
    return dict(styles=FAMILIES,seeds=SEEDS,views=VIEWS,scale=SCALE,goals=OBJECTIVES,
                code={n:identity("revisit/"+n+".py") for n in names})


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("check","register","train","dev","test"))
    p.add_argument("sizes",type=int,nargs="*")
    args=p.parse_args()
    assert set(args.sizes) <= {4,8}
    checks()
    if args.action!="check":
        if args.action=="register":
            assert not any((RUN/"columns"/str(b)/"test").exists() for b in (4,8))
        commit(ROOT/"design.json",scope())
        print(checksum(scope()))
        for b in args.sizes or (4,8):
            if args.action=="train":train(b)
            elif args.action in ("dev","test"):report(b,args.action)
