"""One bit of feedback per fitting turn, with learned context around each mark.

Public language features are independent of the reward and of all other
interviews. We fit a regularized linear decision rule with interaction terms
in a small kernel basis. No transformer parameters are updated here.
"""
from __future__ import annotations

import argparse
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass
from statistics import mean

import numpy as np
from scipy import sparse
from scipy.optimize import minimize

from . import aggregate, efficient as e, seal
from .engine import RUN, cached, checksum, identity
from .infer import key
from .measure import inference, summarize
from .make import load
from .record import grade, public, read
from .search import SEEDS, Outcomes, audit, eligible

ROOT = RUN / "context-votes"
REG = .001
GOALS = ("individual", "joint")
# (manual account readings, three frozen readings, include contexts, include spans)
# All conditions keep the same key parser and the same legal action set.
DESIGNS = {
    "span": (False, False, False, True),
    "span_lm": (False, True, False, True),
    "language": (False, True, True, True),
    "span_rules": (True, False, False, True),
    "constant": (True, True, False, True),
    "voters": (True, True, True, False),
    "conditional": (True, True, True, True),
}
RADIUS = 8


def ngrams(s):
    return (s[i:i+n] for n in (1, 2) for i in range(len(s)-n+1))


def words(body, marks):
    """Return an odd vector (by mention) and an even one (whole account).

    A global name permutation never changes the features in local coordinates.
    Each exchange negates the odd vector in sorted-name coordinates.
    """
    tokens = tuple(re.findall(r"[a-z]+|\d+|[.,;!?]", body.casefold()))
    positions = tuple(tokens.index(m) for m in marks)
    assert len(set(positions)) == 2 and all(tokens.count(m)==1 for m in marks)
    masked = tuple("@" if x in marks else x for x in tokens)
    local = {}
    for sign,i in zip((1, -1), positions, strict=True):
        for side,piece in enumerate((masked[max(i-RADIUS,0):i][::-1], masked[i+1:i+RADIUS+1])):
            for d in range(len(piece)):
                if piece[d] == "@":
                    break
                for n in (1, 2):
                    span = piece[d:d+n]
                    if len(span)==n and "@" not in span:
                        local.setdefault((side, span), []).append(sign / math.sqrt(d+1))
    return {k:math.fsum(v) for k,v in local.items()},dict(Counter(ngrams(masked)))


def l2_features(allrows):
    """Build a fixed-width sparse matrix. A held-out word never affects a fitted vector."""
    vocab = {}
    data,ind,indptr = [],[],[0]
    for row in allrows:
        norm = math.sqrt(math.fsum(x*x for x in row.values()))
        if norm:
            for k,v in row.items():
                if v:
                    ind.append(vocab.setdefault(k,len(vocab)))
                    data.append(v/norm)
        indptr.append(len(data))
    return sparse.csr_matrix((data, ind, indptr),shape=(len(indptr)-1,len(vocab)))


@dataclass
class Cases:
    block: e.Block
    vectors: list

    @classmethod
    def init(cls,b,part):
        block=e.data(b,part)
        evidence=[read(public(r)) for r in block.rows]
        return cls(block,[words(t.account,t.marks) for t in evidence])

    def paid(self,decisions,phase,ledger):
        assert len(decisions)==len(self.block.rows)
        grades=[grade(r,i) for r,i in zip(self.block.rows,decisions,strict=True)]
        result=Outcomes([x["hit"] for x in grades],[x["unsupported"] for x in grades])
        ledger.append(dict(phase=phase,n=len(decisions),actions=checksum(decisions),
                           outcomes=checksum([result.hit,result.harm])))
        assert sum(z["n"] for z in ledger)<=32768
        return result

    def reference(self):
        return [o.anchor() for o in self.block.obs]


@dataclass
class Features:
    cases: Cases
    train: Cases
    context: np.ndarray
    span: np.ndarray

    @classmethod
    def build(cls,cases,train):
        def gram(v):
            n=len(train.vectors)
            x=l2_features([z[v] for z in train.vectors+cases.vectors])
            return (x[n:] @ x[:n].T).toarray()
        return cls(cases,train,gram(1),gram(0))

    @staticmethod
    def votes(inputs,design):
        rules,neural,_,_=DESIGNS[design]
        v=np.array([o.features() for o in inputs.block.obs])
        if not rules:
            v[:,:-3]=0.
        if not neural:
            v[:,-3:]=0.
        return v

    def kernel(self,design):
        _,_,context,span=DESIGNS[design]
        raw=self.votes(self.cases,design)@self.votes(self.train,design).T
        return (raw*(1+4*self.context) if context else raw)+(9*self.span if span else 0.)

    def predict(self,model):
        """Order frozen readings by the instance-specific absolute weight."""
        design=model["design"]
        rules,neural,contexts,span=DESIGNS[design]
        beta=np.asarray(model["dual"])
        train=self.votes(self.train,design)
        coeff=np.broadcast_to(beta@train,(len(self.cases.vectors),train.shape[1])).copy()
        if contexts:
            coeff+=4*(self.context@(train*beta[:,None]))
        bias=(9*(self.span@beta) if span else np.zeros(len(coeff)))
        # The contributions of the frozen readings are bounded by the
        # absolute instance-specific coefficients because each score lies in [-1,1].
        static=np.array([x.legacy+x.extra for x in self.cases.block.obs])
        cheap=bias+np.sum(coeff[:,:-3]*static,axis=1)
        choices,cost,ties=[],[],0
        for k,x in enumerate(self.cases.block.obs):
            if rules and x.numeric is not None:
                choices.append(x.select(x.numeric))
                cost.append(0)
                continue
            w=coeff[k,-3:]
            used=0
            z=cheap[k]
            remaining=sorted(range(3),key=lambda j:(-abs(w[j]),j)) if neural else []
            while remaining:
                if abs(z)>math.fsum(abs(w[j]) for j in remaining)+1e-9:
                    break
                j=remaining.pop(0)
                if w[j]:
                    z+=w[j]*x.signals[j]
                    used+=1
            target=int(z<0.) if abs(z)>1.e-10 else self.cases.block.first[k]
            ties+=int(abs(z)<=1.e-10)
            choices.append(x.select(target))
            cost.append(used)
        # Compare on all inputs with the dense expression in the training basis.
        direct=self.kernel(design)@beta
        for i,(v,x) in enumerate(zip(direct,self.cases.block.obs,strict=True)):
            if rules and x.numeric is not None:
                continue
            decision=x.select(int(v<0.) if abs(v)>1.e-10 else self.cases.block.first[i])
            assert choices[i]==decision,(design,i,v)
        return choices,cost,ties


def solve(g,truth,joint):
    assert g.shape==(len(truth),len(truth)) and np.max(np.abs(g-g.T))<1e-9
    vals,vec=np.linalg.eigh(g)
    assert vals.min()>-1.e-8
    keep=vals>1.e-10
    u=vec[:,keep]
    d=vals[keep]**.5
    # Orthogonal coordinates of the examples. L2 here is the primal norm.
    x=(u*d)*truth[:,None]
    opt=minimize(aggregate.loss,np.zeros(len(d)),args=(x,4. if joint else 0.,REG),
                 method="L-BFGS-B",jac=True,options=dict(maxiter=500,gtol=1e-9,ftol=1.e-13))
    residual=float(np.max(np.abs(opt.jac)))
    assert opt.success and residual<1.e-5,(opt.message,residual)
    beta=u@(opt.x/d)
    assert np.max(np.abs(g@beta-truth*(x@opt.x)))<1.e-6
    return beta,dict(objective=float(opt.fun),residual=residual,rank=int(keep.sum()))


def filename(b,design,goal,trial):
    return ROOT/"models"/str(b)/f"{design}-{goal}-{trial}.json"


def fit(b):
    train,screen,confirm=[Cases.init(b,k) for k in ("fit","screen","confirm")]
    initial=[]
    base=train.paid(train.reference(),"fit",initial)
    truth=np.asarray([o.truth(r) for o,r in zip(train.block.obs,base.hit,strict=True)])
    assert set(truth)=={-1,1}
    probes=[Features.build(x,train) for x in (train,screen,confirm)]
    numeric=np.array([o.numeric is not None for o in train.block.obs]).reshape(-1,4)
    assert np.all(numeric==numeric[:,0,None])
    for design,config in DESIGNS.items():
        gram=probes[0].kernel(design)
        for t in SEEDS:
            rng=np.random.default_rng(key("early-exit",t))
            sample=np.sort(rng.choice(len(numeric),size=256,replace=False))
            subset=sample[~numeric[sample,0]] if config[0] else sample
            arr=(subset[:,None]*4+np.arange(4)).ravel()
            for goal in GOALS:
                idx=rng.permutation(arr) if goal=="individual" else arr
                weights,stats=solve(gram[np.ix_(idx,idx)],truth[idx],goal=="joint")
                beta=np.zeros(len(gram))
                beta[idx]=weights
                model=dict(design=design,goal=goal,seed=t,dual=beta.tolist(),stats=stats,
                           sample=sample.tolist(),rows=len(idx))
                ledger=initial.copy()
                gate=[]
                for part,probe in zip(("screen","confirm"),probes[1:],strict=True):
                    old=probe.cases.paid(probe.cases.reference(),part,ledger)
                    candidate=probe.predict(model)[0]
                    new=probe.cases.paid(candidate,part,ledger)
                    gate.append(eligible(old,new) if part=="screen" else audit(old,new))
                assert sum(x["n"] for x in ledger)==9472
                model.update(eligible=gate[0],confirm=gate[1],accepted=bool(gate[0] and gate[1]["accepted"]),
                             ledger=ledger,size=b)
                seal.commit(filename(b,design,goal,t),model)
                print(b,design,t,goal,round(stats["objective"],3),gate[1]["net"],
                      gate[1]["breaks"],model["accepted"],flush=True)


def report(b,part):
    if part=="test":
        seal.finished(b)
    train=Cases.init(b,"fit")
    held=Cases.init(b,part)
    features=Features.build(held,train)
    post=cached(b,part,"end")
    def results(choices,calls,ties):
        rows=summarize(held.block.rows,choices,post)
        assert all(r["flips_item"]==1 for r in rows["groups"])
        return dict(scores=rows["means"],actions=checksum(choices),mean_calls=mean(calls),
                    ties=ties,by_calls=dict(Counter(map(str,calls))),
                    outcomes={k:[g[k] for g in rows["groups"]] for k in ("joint","full","unsupported")})
    ref_choices,ref_cost,ref_ties=held.block.evaluate(None)
    ref=results(ref_choices,ref_cost,sum(ref_ties))
    final={"reference":ref}
    for design,goal in itertools.product(DESIGNS,GOALS):
        trials=[]
        for t in SEEDS:
            path=filename(b,design,goal,t)
            record=seal.read(path)
            pred=results(*features.predict(record))
            trials.append(dict(seed=t,accepted=record["accepted"],digest=identity(path),
                               raw=pred,approved=pred if record["accepted"] else ref))
        final[design+"-"+goal]=trials
        print(part,b,design,goal,*[round(100*mean(r[k]["scores"]["joint"] for r in trials),2)
                    for k in ("raw","approved")],sum(r["accepted"] for r in trials))
    def compare(left,right):
        return {m:inference(np.mean([np.subtract(u["raw"]["outcomes"][m],v["raw"]["outcomes"][m])
            for u,v in zip(final[left],final[right],strict=True)],axis=0),safety=m=="unsupported")
            for m in ("joint","full","unsupported")}
    contrasts={d:compare("conditional-joint",d) for d in ("conditional-individual","constant-joint",
                "language-joint","span_rules-joint","voters-joint")}
    seal.commit(ROOT/part/f"{b}.json",dict(rows=final,diagnostics=contrasts))


def check():
    body="I read blue first and looked again at the yellow one."
    x,y=words(body,("blue","yellow"))
    u,v=words(body,("yellow","blue"))
    assert x=={k:-z for k,z in u.items()} and y==v
    g=np.array([[1.,-1.,.3,-.3],[-1.,1.,-.3,.3],[.3,-.3,1.,-1.],[-.3,.3,-1.,1.]])
    t=np.array([1,-1,1,-1])
    for grouped in (False,True):
        dual,_=solve(g,t,grouped)
        assert min(t*(g@dual))>0.
    # Scores in local coordinates must reverse in sorted-name coordinates.
    for part in ("fit","screen","confirm","dev"):
        rows=load(part)
        seen=[read(public(r)) for r in rows]
        projected=[words(t.account,t.marks) for t in seen]
        for i in range(0,len(projected),4):
            for j in (0,1):
                a,c=projected[i+j]
                opposite,d=projected[i+j+2]
                switch=seen[i+j].marker_order("account")!=seen[i+j+2].marker_order("account")
                assert c==d
                if switch:
                    assert a=={k:-z for k,z in opposite.items()}
                else:
                    assert a==opposite
                # Independently exercise an actual change of the coordinate
                # order here, even for pairs where only the legend changed.
                src=seen[i+j]
                rev,other=words(src.account,src.marks[::-1])
                assert a=={k:-z for k,z in rev.items()} and c==other
    print("Checked odd and even features and the two losses")


def register():
    plan=dict(engine=e.scope(),script=identity(__file__),designs={k:list(v) for k,v in DESIGNS.items()},
              context_multiplier=4,span_multiplier=9,marks=RADIUS,penalty=REG,
              seeds=list(SEEDS),fitting=256,reference="fixed numbers and three views",
              study="conditional-joint, all comparators descriptive after examining development errors")
    if not (ROOT/"design.json").exists():
        assert not any((RUN/"columns"/str(b)/"test").exists() for b in (4,8))
    seal.commit(ROOT/"design.json",plan)
    print("Study",checksum(plan),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("check","register","train","dev","test"))
    cli.add_argument("sizes",type=int,nargs="*")
    a=cli.parse_args()
    assert set(a.sizes)<={4,8}
    if a.action=="check":
        check()
    else:
        register()
        for b in a.sizes or (4,8):
            if a.action=="train":
                fit(b)
            if a.action in ("dev","test"):
                report(b,a.action)
