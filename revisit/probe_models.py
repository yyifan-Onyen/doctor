"""Fit and persist single-turn readouts from a fixed budget of binary feedback.

Every model is linear in features of the current account. All deployment
parameters are saved in primal form. Neither test features nor neighbor
indices enter fitting or feature normalization. The solver and structures
are defined before looking at any additional source.
"""
import argparse
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from itertools import product
import os

import numpy as np

from . import qualified, swap_fit as f, swap_state as st
from .engine import identity, checksum
from .seal import commit, read
from .record import public

DIRECT = ("question","verify")
BOTH = f.Recipe(styles=DIRECT)
LIGHT = replace(BOTH, depths=(1,2,3))  # middle layers
ROOT = st.ROOT / "fits"
EXTRA = "_surface"


@dataclass(frozen=True)
class Blueprint:
    core: f.Recipe
    clauses: bool=False

    def __post_init__(self):
        if self.clauses:
            assert self.core.styles==DIRECT and self.core.axis=="odd"


MODELS = {
    "question": Blueprint(f.Recipe()),
    "verify": Blueprint(f.Recipe(styles=("verify",))),
    "raw": Blueprint(f.Recipe(styles=("bare",))),
    "odd": Blueprint(BOTH),
    "one": Blueprint(replace(BOTH,axis="first")),
    "even": Blueprint(replace(BOTH,axis="even")),
    "last": Blueprint(replace(BOTH,depths=f.LAST)),
    "middle": Blueprint(LIGHT),
    "early": Blueprint(replace(BOTH,depths=f.FIRST)),
    "mean": Blueprint(replace(BOTH,tilt=0.)),
    "all-grades": Blueprint(replace(BOTH,tilt=0.,propagated=False)),
    "offset": Blueprint(replace(BOTH,anchor=.5)),
    "structured": Blueprint(BOTH,True),
    "structured-mean": Blueprint(replace(BOTH,tilt=0.),True),
    "full": Blueprint(replace(BOTH,pool="full")),
    "full-mean": Blueprint(replace(BOTH,pool="full",tilt=0.)),
    "full-structured": Blueprint(replace(BOTH,pool="full"),True),
    "full-control": Blueprint(replace(BOTH,pool="full",tilt=0.),True),
}
SMALL=tuple(k for k,c in MODELS.items() if c.core.pool=="small")
LARGE=tuple(k for k in MODELS if k not in SMALL)


@lru_cache(maxsize=8)
def cues(part):
    """One linguistic vote per indicator. Express all signs in mention order."""
    forms,inv=st.index(part)
    observations=np.zeros((len(forms),len(qualified.NAMES)),dtype=float)
    ready=np.zeros(len(forms),dtype=bool)
    for r,j in zip(st.corpus(part),inv,strict=True):
        turn=f.read(public(r))
        first=turn.marker_order("account")[0]
        votes=qualified.observe(turn)
        z=np.asarray([0 if u is None else (1 if u==first else -1) for u in votes],dtype=float)
        if ready[j]:
            assert np.array_equal(observations[j],z)
        else:
            observations[j],ready[j]=z,True
    assert ready.all()
    return f.normalized(observations)


def components(b,part,spec):
    recipe=spec.core
    if spec.clauses:
        yield EXTRA,cues(part),0.
    for style in recipe.styles:
        h,score,_,_,_=st.collect(b,part,style)
        x,m=recipe.compute(h,score)
        yield style,x,m
        del h,x


def channels(spec):
    return (*spec.core.styles,EXTRA) if spec.clauses else spec.core.styles


def solve(b,spec):
    recipe=spec.core
    parts=f.POOLS[recipe.pool]
    ticks,y,ledger=f.fitting(parts,recipe.propagated)
    def concat(name):
        if name==EXTRA:
            return np.concatenate([cues(part) for part in parts],axis=0),0.
        return f.matrix(b,parts,recipe,name)
    gram=0.
    offset=np.zeros(int(ticks.max())+1)
    for name in channels(spec):
        u,z=concat(name)
        gram+=u@u.T
        offset+=z
        del u
    g=gram[np.ix_(ticks,ticks)]
    dual,obj=f.solve(g,y,offset[ticks],recipe)
    w=np.bincount(ticks,weights=dual,minlength=len(gram))
    pred=np.zeros(len(gram))
    params={}
    for name in channels(spec):
        u,_=concat(name)
        params[name]=w@u
        pred+=u@params[name]
        del u
    assert np.max(abs(g@dual-pred[ticks]))<1.e-7
    norm=float(sum(v@v for v in params.values()))
    return params,dict(**obj,n=len(ledger),ledger=checksum(ledger),norm=norm,unique=len(w))


def stamp(b,name):
    spec=MODELS[name]
    inputs={}
    for part,style in product(f.POOLS[spec.core.pool],spec.core.styles):
        base=st.directory(b,part,style)
        inputs[part+"/"+style]=[identity(base/"log.json"),identity(base/"records.npz")]
    return dict(label=name,size=b,design=asdict(spec),source=inputs,code=identity(__file__),
                front=identity(st.__file__),backend=identity(f.__file__),
                votes=identity(qualified.__file__),language=list(qualified.NAMES))


def base(b,name):
    return ROOT/str(b)/name


def fit(b,name):
    target=base(b,name)
    if not (target/"manifest.json").exists():
        target.mkdir(parents=True,exist_ok=True)
        info=stamp(b,name)
        vectors,details=solve(b,MODELS[name])
        tmp=target/f"parameters-{os.getpid()}.npz"
        path=target/"parameters.npz"
        np.savez(tmp,**vectors)
        try:
            if not path.exists():
                os.link(tmp,path)
            assert identity(path)==identity(tmp)
        finally:
            tmp.unlink()
        commit(target/"manifest.json",dict(info=info,fit=details,weights=identity(path)))
    return Model.load(b,name)


@dataclass
class Model:
    size: int
    spec: Blueprint
    params: dict
    details: dict

    @classmethod
    @lru_cache(maxsize=40)
    def load(cls,b,name):
        root=base(b,name)
        meta=read(root/"manifest.json")
        path=root/"parameters.npz"
        assert checksum(meta["info"])==checksum(stamp(b,name)) and identity(path)==meta["weights"]
        rec=MODELS[name]
        with np.load(path,allow_pickle=False) as dat:
            assert set(dat.files)==set(channels(rec))
            w={k:np.array(dat[k]) for k in dat.files}
        assert all(v.ndim==1 and np.isfinite(v).all() for v in w.values())
        assert meta["fit"]["residual"]<1.e-5
        return cls(b,rec,w,meta["fit"])

    def decision(self,part):
        values=0.
        for key,u,z in components(self.size,part,self.spec):
            values+=u@self.params[key]+z
        return values[st.index(part)[1]]


def check(b):
    for name in ("odd","structured","mean","all-grades"):
        obj=Model.load(b,name)
        if not obj.spec.clauses:
            ref=f.Reader.train(b,obj.spec.core)
            assert ref.details["ledger"]==obj.details["ledger"]
            np.testing.assert_allclose(obj.decision("dev"),ref.decision("dev"),atol=1.e-7)
    mean=Model.load(b,"mean")
    costlier=Model.load(b,"all-grades")
    assert costlier.details["n"]==4*mean.details["n"]
    a=mean.decision("dev")
    c=costlier.decision("dev")
    assert np.array_equal(np.sign(a),np.sign(c))
    print("independent and propagated mean signed margins",b,np.max(abs(a-c)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("small","large","check","read"))
    parser.add_argument("b",type=int,choices=(4,8))
    parser.add_argument("--names",nargs="+",choices=MODELS)
    args=parser.parse_args()
    if args.mode=="check":
        check(args.b)
    else:
        menu=SMALL if args.mode=="small" else LARGE if args.mode=="large" else list(MODELS)
        for name in (args.names or menu):
            obj=fit(args.b,name) if args.mode!="read" else Model.load(args.b,name)
            score=f.assess("dev",obj.decision("dev"))
            print(args.b,name,obj.details["n"],score["joint"],score["unsupported"],
                  checksum(obj.details),flush=True)

