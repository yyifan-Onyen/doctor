"""Compare normalized evidence in one statement and its two extracted records.

All voters are functions of the single input. Recording a proposed decision
for every voter is separate from applying the graders. The masked transition
only changes the evidence channel. It never changes a numeric calculation.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from . import probe_models as pm, probe_scalar as out, swap_restate as separate
from .record import public,read
from .strong_rules import comparative
from .heuristics import mechanical

f,st=pm.f,pm.st
ARMS=("notes","match","tags","check")
BASE=("odd","mean","structured","structured-mean","cues","cues-scalars",
      "vocabulary","middle","full","full-structured")
COMBINED=("odd","structured","cues-scalars","vocabulary","full-structured")


@dataclass
class Channel:
    logits: np.ndarray
    calls: np.ndarray
    tokens: np.ndarray

    def __post_init__(self):
        assert self.calls.shape==self.tokens.shape==self.logits.shape
        assert self.logits.ndim==1 and np.isfinite(self.logits).all()
        assert np.all(self.calls>=0) and np.all(self.tokens>=0)
        assert np.array_equal(self.calls>0,self.tokens>0)

    def from_pair(self,other,keep=True,scale=1.):
        use=other.calls>0
        if keep:
            return Channel(self.logits+scale*other.logits,self.calls+other.calls,self.tokens+other.tokens)
        return Channel(*[np.where(use,getattr(other,k),getattr(self,k))
                         for k in ("logits","calls","tokens")])


@lru_cache(maxsize=8)
def records(part):
    return [public(r) for r in st.corpus(part)]


@lru_cache(maxsize=8)
def presentation(part):
    entries=[read(t) for t in records(part)]
    first=np.array([e.marker_order("account")[0] for e in entries])
    key=np.array([mechanical(e) for e in entries])
    numeric=np.array([comparative(e) for e in entries])
    legal=np.array([e.legal() for e in entries])
    assert set(np.unique(first))=={0,1} and legal.shape==(len(entries),2)
    return first,key,numeric,legal


def underlying(part,logits,use_numeric=True):
    first,key,number,_=presentation(part)
    assert len(first)==len(logits)
    answer=first^key^(logits<0)
    mask=np.zeros(len(first),bool)
    if use_numeric:
        mask=np.fromiter((x is not None for x in number),dtype=bool,count=len(number))
        answer[mask]=key[mask]^number[mask].astype(int)
    return answer,mask


def outcome(part,channel,use_numeric=True):
    answer,mask=underlying(part,channel.logits,use_numeric=use_numeric)
    legal=presentation(part)[3]
    i=np.arange(len(answer))
    return legal[i,answer],channel.calls*(~mask),channel.tokens*(~mask)


def costs(b,part,styles,one=False):
    _,stats,tick=out.scores(b,part)
    use=1 if one else 2
    charged=np.zeros(len(tick),dtype=int)
    for k in styles:
        if k in stats:
            l=stats[k]
        else:
            _,_,l,alt,_=st.collect(b,part,k)
            assert np.array_equal(tick,alt)
        charged+=l[tick,:use].sum(1)
    return np.full(len(tick),use*len(styles),dtype=int),charged


@lru_cache(maxsize=96)
def supervised(b,part,key):
    p=pm.Model.load(b,key)
    assert part not in f.POOLS[p.spec.core.pool]
    recipe=p.spec.core
    n,t=costs(b,part,recipe.styles,recipe.axis in ("first","second"))
    return Channel(p.decision(part),n,t)


def scalar(b,part):
    result={}
    for key,w in out.decisions(b,part).items():
        styles=() if key=="cues" else pm.DIRECT
        one=key.endswith(("-first","-left","-right"))
        for tag in pm.DIRECT:
            if key.startswith(tag+"-"):
                styles=(tag,)
        count,time=costs(b,part,styles,one)
        # For the opposite orientation use the second, rather than first,
        # prompt length. Colors can have different tokenizations in context.
        if key.endswith("-left"):
            _,spans,inv=out.scores(b,part)
            time=spans[styles[0]][inv,1].astype(int)
        result[key]=Channel(w,count,time)
    return result


def records_read(b,part,what,one=False):
    v=separate.collect(b,part,what)
    if one:
        return Channel(v.scores[:,0],v.accepted.astype(int),v.costs[:,0])
    return Channel(v.odd,v.accepted.astype(int)*2,v.costs.sum(1))


def bank(b,part,presets=None,forms=ARMS):
    items=scalar(b,part)
    for label in (presets or pm.MODELS):
        if part not in f.POOLS[pm.MODELS[label].core.pool]:
            assert label not in items
            items[label]=supervised(b,part,label)
    components={k:records_read(b,part,k) for k in forms}
    for arm in components:
        for name in COMBINED:
            if name not in items:continue
            items[f"{name}+{arm}"]=items[name].from_pair(components[arm])
            items[f"{name}>{arm}"]=items[name].from_pair(components[arm],keep=False)
        if "structured" in items:
            one=records_read(b,part,arm,one=True)
            items[f"structured+{arm}-one"]=items["structured"].from_pair(one)
    if "notes" in components:
        for name in BASE:
            if name not in items: continue
            items.setdefault(f"{name}+notes",items[name].from_pair(components["notes"]))
    return items


def pilot(b,part,models=("odd","structured","structured-mean")):
    assert part in ("dev","screen","confirm")
    views=tuple(x for x in ARMS if separate.path(b,part,x).is_file())
    allitems=bank(b,part,presets=models,forms=views)
    print("corpus",b,part,len(allitems),views)
    for name,c in allitems.items():
        actions,queries,tokens=outcome(part,c)
        score=f.score(part,actions)
        if name=="structured":
            assert score==f.assess(part,c.logits)
        print(b,part,name,*(round(100*z,3) for z in (
            score["joint"],score["hit"],score["unsupported"],score["by_kind"]["10"],score["by_kind"]["11"])),
            round(queries.mean(),3),round(tokens.mean(),1),flush=True)


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("part",choices=("dev","screen","confirm"))
    p.add_argument("--models",nargs="+",choices=pm.MODELS)
    args=p.parse_args()
    pilot(args.size,args.part,models=args.models or ("odd","structured","structured-mean"))

