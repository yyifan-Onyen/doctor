"""Compare the 320-bit reader against stronger existing first-step policies.

For old cascades, account only for the forwards reached on that input.
All counts are per independent decision even if prompts are identical.
"""
import argparse
from dataclasses import dataclass
import numpy as np

from . import swap_match as ref, probe_solution as model, probe_deploy as deploy
from .engine import checksum

v,f=model.votes, model.f

VIEWS = {
    "index":("0",), "reverse":("swap",), "index_names":("0","swap"),
    "index_letters":("0","options"), "index_cross":("0","both"),
    "four":("0","swap","options","both"), "list_single":("list",),
    "list_pair":("list","list-inverse"),"complete_single":("complete",),
    "complete_pair":("complete","complete-inverse"),
    "renderings":("0","swap","list","list-inverse","complete","complete-inverse"),
}
ABLATE=("resolve-structured","resolve-vocabulary","resolve-cues-scalars","lex-structured")


@dataclass
class Column:
    actions: np.ndarray
    calls: np.ndarray
    tokens: np.ndarray

    def __post_init__(self):
        n=len(self.actions)
        assert self.actions.shape==self.calls.shape==self.tokens.shape==(n,)
        assert (self.calls>=0).all() and (self.tokens>=0).all()
        assert np.array_equal(self.calls==0,self.tokens==0)
        assert (self.actions>=0).all() and (self.actions<6).all()

    def replace(self,mask,other):
        return Column(*[np.where(mask,getattr(other,k),getattr(self,k)) for k in ("actions","calls","tokens")])


def column(part,value,numeric=True):
    return Column(*v.outcome(part,value,use_numeric=numeric))


def replay(r,part):
    actions,usage=r.legacy()
    baseline=r.direct()
    assert set(baseline)==set(VIEWS)
    total={**actions,**baseline}
    result={}
    n=len(r.turns)
    numeric=v.presentation(part)[2]
    check=np.array([x is None for x in numeric])
    costs={**VIEWS,"hand":(),"key-numbers":ref.margins.ANCHOR,**ref.selected(r.size)}
    for name,keys in costs.items():
        physical=np.zeros(n,dtype=int)
        for k in keys:
            physical+=np.asarray(r.tokens[str(k)])
        result[name]=Column(np.array(total[name],dtype=int),check*len(keys),check*physical)
    certain={}
    for seed in ref.SEEDS:
        previous=ref.interpreter(r.size,seed)
        for tag in ref.cascade_run.MODES:
            k=f"{tag}-{seed}"
            columns=[]
            stops=[]
            for i,t in enumerate(r.turns):
                seen=[]
                def lookup(j):
                    assert j not in seen
                    seen.append(j)
                    return r.columns[str(j)][i]
                action,nq,step=previous.act(t,lookup,tag)
                assert action==actions[k][i] and nq==len(seen)==usage[k][i]
                columns.append(sum(r.tokens[str(j)][i] for j in seen))
                stops.append(step=="same")
            result[k]=Column(np.asarray(total[k]),np.asarray(usage[k]),np.asarray(columns))
            if tag=="full-certain":
                certain[seed]=np.asarray(stops,dtype=bool)
                assert not np.any(certain[seed] & (result[k].calls!=0))
    assert set(total)==set(result)
    return result,certain


def make(b,part,learned):
    origin=ref.Reference.build(b,part)
    result,consensus=replay(origin,part)
    has_description=np.array([model.lexical.parser.form(t) is not None for t in origin.turns])
    for seed in ref.SEEDS:
        previous=result[f"full-certain-{seed}"]
        for k in ABLATE:
            # An old gate can skip a direct mention. It never overrides
            # the numerical calculation or the isolated reference check.
            score=learned[k]
            mask=consensus[seed] & ~has_description
            result[f"early-{k}-{seed}"]=score.replace(mask,previous)
            result[f"route-{k}-{seed}"]=score.replace(~has_description,previous)
    return result


def actions(b,part,large=True):
    assert part in ("dev","reserve")
    channels=model.resolvers(b,part,flat=not large)
    out={k:column(part,x) for k,x in channels.items()}
    for k in ("vocabulary","odd","structured",model.PAIRED):
        out[f"nomath-{k}"]=column(part,channels[k],False)
    matched=make(b,part,out)
    assert not set(out)&set(matched)
    out.update(matched)
    assert np.array_equal(out[model.PAIRED].actions,out["expanded-robust-320"].actions)
    detail=deploy.audit(b,part)
    assert detail["decisions"]==checksum(out[model.PAIRED].actions.tolist())
    return out,detail


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    args=p.parse_args()
    out,detail=actions(args.size,"dev")
    print(len(out),"policies")
    for k,col in out.items():
        z=f.score("dev",col.actions)
        print(k,*(round(100*z[x],3) for x in ("joint","hit","unsupported")),
          round(col.calls.mean(),3),round(col.tokens.mean(),2),flush=True)
