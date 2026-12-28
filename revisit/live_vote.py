"""Primal inference for the two approved local readers.

A deployment record contains coefficients and a vocabulary derived from
the fitting material. Evaluating a new input does not construct a Gram
matrix or require a second history. The dense archive is used only in
the external equivalence test below.
"""
import argparse
import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from . import efficient, exit_time, local_vote as lv, seal
from .engine import checksum, identity
from .record import public, read
from .search import SEEDS, SIZES

ROOT = lv.ROOT / "primal"
METHODS = ("constant", "conditional")
EPS = 1.e-9
TIE = 1.e-10


def unit(row):
    scale = math.sqrt(math.fsum(x * x for x in row.values()))
    if scale:
        for token, value in row.items():
            if value:
                yield token, value / scale


def entry(b, method, seed):
    assert b in SIZES and method in METHODS and seed in SEEDS
    return ROOT / "weights" / str(b) / f"{method}-{seed}.json"


def pack(train, b, method, seed):
    """Expand the finite sum of kernels in the primal basis, once."""
    path = lv.filename(b, method, "joint", seed)
    source = seal.read(path)
    assert source["accepted"] and source["design"] == method
    v = lv.Features.votes(train, method).tolist()
    beta = source["dual"]
    base = [math.fsum(y * x for x, y in zip(col, beta, strict=True)) for col in zip(*v, strict=True)]
    local, whole = defaultdict(list), defaultdict(list)
    for coef, (near, text), votes in zip(beta, train.vectors, v, strict=True):
        if coef == 0:
            continue
        for feature, x in unit(near):
            local[feature].append(coef * x)
        if method == "conditional":
            for feature, x in unit(text):
                whole[feature].append((coef * x, votes))
    spans = [(side, seq, 9 * math.fsum(weights)) for (side, seq), weights in sorted(local.items())]
    context = [(seq, [4 * math.fsum(w * vector[k] for w, vector in terms) for k in range(len(base))])
               for seq, terms in sorted(whole.items())]
    doc = dict(method=method, size=b, seed=seed, split="fit", source=identity(path), base=base,
               spans=spans, context=context, code=identity(__file__))
    seal.commit(entry(b, method, seed), doc)


@dataclass
class Reader:
    base: tuple
    terms: dict
    context: dict

    @classmethod
    def load(cls, b, design, t):
        row = seal.read(entry(b,design,t))
        assert (row["method"],row["seed"],row["size"]) == (design,t,b)
        assert row["code"] == identity(__file__)
        assert row["source"] == identity(lv.filename(b,design,"joint",t))
        return cls(tuple(row["base"]), {(k,tuple(s)):v for k,s,v in row["spans"]},
                   {tuple(s):v for s,v in row["context"]})

    def prepare(self,turn):
        # Extraction and all hand checks are part of the online execution.
        obs, first = exit_time.prepare(turn)
        if obs.numeric is not None:
            return Decision(obs,first,0.,())
        account = read(turn)
        near,text = lv.words(account.account, account.marks)
        offset = math.fsum(self.terms.get(k,0.) * x for k,x in unit(near))
        weights = list(self.base)
        if self.context:
            for token,x in unit(text):
                if token in self.context:
                    for j,a in enumerate(self.context[token]):
                        weights[j] += x*a
        cheap = offset + math.fsum(x*w for x,w in zip(obs.features(),weights[:-3],strict=True))
        return Decision(obs, first, cheap, tuple(weights[-3:]))


@dataclass(frozen=True)
class Decision:
    obs: efficient.Observation
    first: int
    cheap: float
    values: tuple

    def act(self, margin):
        if self.obs.numeric is not None:
            return self.obs.select(self.obs.numeric)
        return self.obs.select(int(margin < 0.) if abs(margin)>TIE else self.first)

    def decide(self, request, order=None, dense=False):
        w = self.values
        if order is None:
            order = sorted(range(len(w)), key=lambda j:(-abs(w[j]),j))
        assert sorted(order) == list(range(len(w)))
        z = self.cheap
        calls = 0
        for i,j in enumerate(order):
            if not dense and abs(z)>math.fsum(abs(w[k]) for k in order[i:]) + EPS:
                break
            if w[j]:
                x = request(j)
                assert abs(x)<=1.
                z += w[j] * x
                calls += 1
        return self.act(z),calls

    def hindsight(self, signals):
        """Fewest observations needed under the strict margin stopping rule.

        A known contribution c_j improves the lower bound for direction s
        by |w_j| + s c_j. Taking the largest improvements first is optimal.
        The method here is diagnostic and cannot execute without signals.
        """
        if not self.values:
            return 0
        parts = [w*x for x,w in zip(signals,self.values,strict=True)]
        z = self.cheap + math.fsum(parts)
        s = 1 if z>=0. else -1
        order = sorted(range(len(parts)),key=lambda i:(-abs(self.values[i])-s*parts[i],i))
        return self.decide(signals.__getitem__,order)[1]


def check_reader(b,design,t,held,part):
    model = Reader.load(b,design,t)
    actions,calls,lower,reverse=[],[],[],[]
    for row,obs in zip(held.rows,held.obs,strict=True):
        rule = model.prepare(public(row))
        readout = obs.signals.__getitem__
        action,used = rule.decide(readout)
        assert rule.decide(readout,dense=True)[0]==action
        bound = rule.hindsight(obs.signals)
        assert bound<=used
        values = []
        # Brute-force check across *all* six policies for these three views.
        for order in itertools.permutations(range(len(rule.values))):
            out,n = rule.decide(readout,order)
            assert out==action
            values.append(n)
        assert bound==min(values)
        order=sorted(range(len(rule.values)),key=lambda i:(abs(rule.values[i]),i))
        reverse.append(rule.decide(readout,order)[1])
        actions.append(action)
        calls.append(used)
        lower.append(bound)
    dense=seal.read(lv.ROOT/part/f"{b}.json")["rows"][design+"-joint"][SEEDS.index(t)]["approved"]
    assert dense["actions"]==checksum(actions)
    assert dense["by_calls"]==dict(Counter(map(str,calls))) and dense["mean_calls"]==mean(calls)
    record=dict(ledger=identity(entry(b,design,t)),choices=checksum(actions),calls=calls,hindsight=lower,
                reversed=reverse,reader_bytes=entry(b,design,t).stat().st_size,
                overpayment=sum(u>v for u,v in zip(calls,lower,strict=True)))
    seal.commit(ROOT/part/str(b)/f"{design}-{t}.json",record)
    print(part,b,design,t,len(calls),sum(calls),sum(lower),sum(reverse),record["overpayment"],flush=True)


def scope():
    return dict(models={f"{b}-{m}-{t}":identity(lv.filename(b,m,"joint",t))
                        for b,m,t in itertools.product(SIZES,METHODS,SEEDS)},
                code={k:identity(f"revisit/{k}.py") for k in ("live_vote","exit_time","local_vote",
                                                            "efficient","policy","record","strong_rules")},
                tolerance=EPS,tie=TIE,order="decreasing absolute weight")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("prepare","dev","test"))
    p.add_argument("--sizes",nargs="+",type=int,choices=SIZES,default=SIZES)
    a=p.parse_args()
    if a.part=="prepare":
        seal.commit(ROOT/"plan.json",scope())
        print("Primal policy",checksum(scope()),flush=True)
        for b in a.sizes:
            train=lv.Cases.init(b,"fit")
            for k,t in itertools.product(METHODS,SEEDS):
                pack(train,b,k,t)
    else:
        assert seal.read(ROOT/"plan.json")==scope()
        for b in a.sizes:
            if a.part=="test":
                assert seal.finished(b)
            data=lv.Cases.init(b,a.part).block
            for k,t in itertools.product(METHODS,SEEDS):
                check_reader(b,k,t,data,a.part)
