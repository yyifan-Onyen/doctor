"""Online resolving reader with no access to group information or options of other cases."""

import argparse
from dataclasses import dataclass

import numpy as np

from . import probe_phrases as ph, probe_models as pm
from .record import read
from .strong_rules import comparative

st, f = pm.st,pm.f
STYLE="notes"


@dataclass(frozen=True)
class Decision:
    action: int
    route: str
    calls: int
    tokens: int
    margin: float | None


@dataclass(frozen=True)
class Response:
    residual: np.ndarray | None
    margin: np.ndarray
    lengths: np.ndarray


def language(e):
    first=e.marker_order("account")[0]
    z=pm.qualified.observe(e)
    v=np.array([0 if t is None else (1 if t==first else -1) for t in z],dtype=float)
    return f.normalized(v)


class Resolve:
    def __init__(self, size):
        fit=pm.Model.load(size,"structured")
        self.params=fit.params
        self.core=fit.spec.core

    def decide(self, turn, request):
        e=read(turn)
        key=f.mechanical(e)
        numeric=comparative(e)
        if numeric is not None:
            return Decision(e.legal()[key^numeric],"numbers",0,0,None)
        description=ph.parser.form(turn)
        text=ph.vote(description)
        if text:
            return Decision(f.choose(turn,text,False),"words",0,0,float(text))
        account=st.canon(turn)
        z=language(e)@self.params[pm.EXTRA]
        calls=0
        tokens=0
        for label in self.core.styles:
            item=request(label,tuple(st.questions(account,label)))
            v,o=self.core.compute(item.residual[None],item.margin[None])
            z+=v[0]@self.params[label]+o[0]
            calls+=2
            tokens+=int(sum(item.lengths))
        if description is not None:
            item=request(STYLE,ph.parser.pair(turn,STYLE))
            assert item.residual is None and item.margin.shape==(2,)
            z+=.5*(float(item.margin[0])-float(item.margin[1]))
            calls+=2
            tokens+=int(sum(item.lengths))
        assert np.isfinite(z)
        return Decision(f.choose(turn,z,False),"indirect" if description else "account",
                        calls,tokens,float(z))


class Live:
    """Run two local forwards per request. Store no previous case."""
    def __init__(self,b):
        self.engine=st.Model(b)

    def __call__(self,label,prompts):
        engine=self.engine
        ids=engine.tokenizer(list(prompts),add_special_tokens=False)["input_ids"]
        assert len(ids)==2
        h=[]
        with engine.torch.inference_mode():
            val=engine.forward(ids,h)
        state=None if label==STYLE else np.stack(h,axis=1)
        return Response(state,val,np.array(list(map(len,ids))))


class Cache:
    """Index existing predictions by their public prompt bytes and nothing else."""
    def __init__(self,b,part):
        from . import swap_restate as sr
        from .record import public
        self.data={}
        views,_=st.index(part)
        for s in pm.DIRECT:
            h,x,n,_,_=st.collect(b,part,s)
            for j,k in enumerate(views):
                terms=tuple(st.questions(k,s))
                assert (s,terms) not in self.data
                self.data[s,terms]=Response(h[j],x[j],n[j])
        r=sr.collect(b,part,STYLE)
        for i,t in enumerate(st.corpus(part)):
            query=ph.parser.pair(public(t),STYLE)
            assert bool(query)==r.accepted[i]
            if query is None:
                continue
            ans=Response(None,r.scores[i],r.costs[i])
            old=self.data.setdefault((STYLE,query),ans)
            assert np.array_equal(old.margin,ans.margin)
            assert np.array_equal(old.lengths,ans.lengths)

    def __call__(self,label,prompts):
        return self.data[label,prompts]


def audit(b,part):
    from collections import Counter
    from . import probe_votes as v,probe_solution as sol
    from .engine import checksum
    obj=Resolve(b)
    cache=Cache(b,part)
    base=v.supervised(b,part,"structured").from_pair(v.records_read(b,part,STYLE))
    panel=sol.use_cue(sol.cues(part),base)
    ans,cost,tokens=v.outcome(part,panel)
    text=v.records(part)
    modes=Counter()
    seen={}
    # Use an order unrelated to data collection or grading.
    for i in sorted(range(len(text)),key=lambda i:f.links.name(text[i])):
        current=obj.decide(text[i],cache)
        assert (current.action,current.calls,current.tokens)==(ans[i],cost[i],tokens[i])
        if current.route!="numbers":
            assert abs(current.margin-panel.logits[i])<1.e-7
        modes[current.route]+=1
        seen[f.links.name(text[i])]=current.action
    assert len(seen)==len(ans)
    detail=dict(n=len(text),requested=int(cost.sum()),tokens=int(tokens.sum()),
              paths=dict(modes),decisions=checksum(ans.tolist()),order=checksum(seen))
    print(b,part,detail,flush=True)
    return detail


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("parts",nargs="+",choices=st.PARTS)
    a=p.parse_args()
    for part in a.parts:
        audit(a.size,part)
