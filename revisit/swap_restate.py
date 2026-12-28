"""Run the four paired readings on matched clauses in a single account."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from . import swap_state as st, swap_match as ref, swap_clauses as text
from .engine import identity,checksum
from .seal import commit,read
from .record import public

ROOT=st.ROOT/'restate'


def path(b,part,name):
    return ROOT/str(b)/part/(name+".json")


@lru_cache(maxsize=28)
def prepare(part,name):
    assert name in text.FAMILY and part in st.PARTS
    rows=st.corpus(part)
    pairs=[text.pair(public(r),name) for r in rows]
    accepted=np.array([x is not None for x in pairs],dtype=bool)
    assert accepted.any() and not accepted.all()
    prompts=[q for pp in pairs if pp is not None for q in pp]
    assert len(prompts)==2*int(accepted.sum())
    return prompts,accepted


def signature(b,part,name):
    prompts,mask=prepare(part,name)
    return dict(size=b,part=part,name=name,model=st.MODELS[b].name,
                scripts=[identity(f) for f in (st.__file__,ref.__file__,text.__file__,__file__)],
                prompts=checksum(prompts),accepted=checksum(mask.tolist()),
                params=identity(str(st.MODELS[b]/"config.json")),
                vocabulary=identity(str(st.MODELS[b]/"tokenizer.json")))


@dataclass
class Reading:
    accepted: np.ndarray
    scores: np.ndarray
    costs: np.ndarray
    report: dict

    @property
    def odd(self):
        return .5*(self.scores[:,0]-self.scores[:,1])


@lru_cache(maxsize=80)
def collect(b,part,name):
    doc=read(path(b,part,name))
    assert doc['stamp']==signature(b,part,name)
    prompts,mask=prepare(part,name)
    assert doc["unique"]==len(set(prompts))
    n=len(mask)
    x=np.zeros((n,2),dtype=float)
    cost=np.zeros((n,2),dtype=int)
    x[mask]=np.asarray(doc["values"]).reshape(-1,2)
    cost[mask]=np.asarray(doc["tokens"]).reshape(-1,2)
    assert np.isfinite(x).all() and np.all(cost[mask]>0)
    assert np.array_equal(x.reshape(-1,4,2)[:,:2],x.reshape(-1,4,2)[:,2:])
    return Reading(mask,x,cost,doc)


def run(b,parts,names):
    loader=None
    for part in parts:
        for name in names:
            refpath=path(b,part,name)
            stamp=signature(b,part,name)
            if not refpath.exists():
                if loader is None:
                    loader=st.Model(b)
                    assert loader.device=='cpu'
                prompts,mask=prepare(part,name)
                doc=ref.forward(loader,prompts)
                commit(refpath,dict(**doc,stamp=stamp))
            packed=collect(b,part,name)
            print(b,part,name,int(packed.accepted.sum()),packed.report["unique"],
                  round(packed.report["seconds"],2),identity(refpath),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("parts",nargs="+",choices=st.PARTS)
    p.add_argument("--views",nargs="+",choices=text.FAMILY,default=text.FAMILY)
    args=p.parse_args()
    run(args.size,args.parts,args.views)

