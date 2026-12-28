"""Replay established first decisions on the 768 follow-up sources.

Every reader uses the same standardized answer and closing model. The
first-action policy never sees a response to its question in advance.
The original test receipt must already be complete. A separate follow-up
receipt authenticates every menu column. No optimization occurs here.
"""
import argparse
from itertools import product

from . import actor_control, baselines, controls, duel, fixed, fusion, policy
from . import seal, swap_state as st
from .engine import Engine, RUN, cached, column, checksum, identity, weights
from .record import LETTERS,public
from .search import SEEDS, config_tuple

SPLIT="followup-768"
BASE=("bm25","prompt",*baselines.OPTIMIZERS)
SHORT=("sft","grpo","ppo")


def grid(b):
    menus={v:None for v in (*fixed.DIRECT,"note","end")}
    menus.update({policy.tag(*p):None for p in policy.ALL_VIEWS})
    menus.update({f"rotate-{k}":None for k in range(1,6)})
    menus.update({f"{m}-{k}":None for m,k in product(("legal","target"),(0,1))})
    menus.update({f"{m}-{t}":None for m,t in product(BASE,SEEDS)})
    menus.update({k:k for k in (*seal.core(b),*actor_control.names(b))})
    menus.update({k:k for arm,k in duel.names(b)})
    return menus


def path(b):
    return st.ROOT/"results"/f"legacy-{b}.json"


def load_config(b,m):
    return seal.read(RUN/"search"/str(b)/(m+".json"))["config"]


def params(b):
    return {k[0]+str(t):load_config(b,k+"-"+str(t)) for k,t in product(("prompt-paired",),SEEDS)} | {
        f"{k}-{t}":load_config(b,"evidence-"+k+"-"+str(t))
        for k,t in product(("paired","hidden"),SEEDS)} | {"single":load_config(b,"single")}


def configs(b):
    pack=params(b)
    for mode,t in product(baselines.OPTIMIZERS, SEEDS):
        name=f"{mode}-{t}"
        pack[name]=seal.read(baselines.ROOT/str(b)/name/"result.json")["note"]
    return pack


def legacy(b):
    assert seal.finished(b)
    original=seal.registry(b)
    specs=grid(b)
    for tag,name in specs.items():
        assert original["plan"]["test"][tag]==name
    return original


def prompts(eng,turns,original):
    b=eng.b
    for mode in fixed.DIRECT:
        fixed.pre(eng,SPLIT,turns,mode)
    fixed.post(eng,SPLIT,turns)
    controls.generate(eng,SPLIT,turns)
    policy.generate(eng,turns,SPLIT)
    c=configs(b)
    for t in SEEDS:
        note=" ".join(policy.prompt_change(j) for j in c[f"p{t}"][0])
        fixed.pre(eng,SPLIT,turns,"base",note,tag=f"prompt-{t}")
        fixed.pre(eng,SPLIT,turns,"bm25",str(t),tag=f"bm25-{t}")
    for label,t in product(baselines.OPTIMIZERS,SEEDS):
        tag=f"{label}-{t}"
        eng.run(SPLIT,tag,baselines.prompts(turns,label,c[tag]),LETTERS)
    for tag in (*seal.core(b),*actor_control.names(b)):
        a=original["models"][tag]
        assert weights(a["adapter"])==a["weights"]
        fixed.pre(eng,SPLIT,turns,"base",path=a["adapter"],tag=tag)
    for arm,tag in duel.names(b):
        a=original["models"][tag]
        assert weights(a["adapter"])==a["weights"]
        eng.run(SPLIT,tag,[fusion.question(t,arm).text for t in turns],adapter=a["adapter"])


def record(b,original,stamp):
    n=len(st.corpus("reserve"))
    specs=grid(b)
    found={p.stem for p in column(b,SPLIT,"end").parent.glob("*.jsonl")}
    assert found==set(specs),(found^set(specs))
    files=[]
    for tag,name in specs.items():
        p=column(b,SPLIT,tag)
        meta=p.with_suffix(".json")
        info=seal.read(meta)
        ref=original["templates"]["test"][tag]
        assert info["adapter"]==("base" if name is None else original["models"][name]["weights"])
        assert all(info[k]==v for k,v in ref.items() if k not in ("n","digest","unique"))
        assert info["n"]==sum(1 for line in p.open())==n*(2 if tag=="end" else 1)
        files.extend([p,meta])
    return dict(size=b,fixed=stamp,original=checksum(original),files=seal.digest(files))


def retrieve(b):
    from .probe_plan import verify
    original=legacy(b)
    stamp=verify()
    rec=seal.read(path(b))
    assert record(b,original,stamp)==rec
    rows=st.corpus("reserve")
    turns=list(map(public,rows))
    results={"orig-"+k:v for k,v in fixed.fixed_methods(b,rows,SPLIT).items()}
    results.update({"orig-"+k:v for k,v in controls.predictions(b,SPLIT,turns).items()})
    results.update({"orig-"+k:v for k,v in duel.predictions(b,SPLIT,turns).items()})
    raws=policy.read_columns(b,turns,SPLIT)
    conf=configs(b)
    for name in ["single",*(f"{m}-{t}" for m,t in product(("paired","hidden"),SEEDS))]:
        rc=config_tuple(conf[name])
        results["orig-"+name]=[policy.render(t,z,rc) for t,z in zip(turns,raws,strict=True)]
    for label,t in product((*BASE,*SHORT),SEEDS):
        tag=f"{label}-{b}-{t}" if label in SHORT else f"{label}-{t}"
        results[f"orig-{label}-{t}"]=[LETTERS.index(v["text"]) for v in cached(b,SPLIT,tag)]
    assert all(len(x)==len(rows) for x in results.values())
    blank=results["orig-blank"]
    assert all(len(set(blank[i:i+4]))==1 for i in range(0,len(rows),4))
    return results,cached(b,SPLIT,"end"),checksum(rec)


def run(b):
    from .probe_plan import verify
    stamp=verify()
    original=legacy(b)
    turns=list(map(public,st.corpus("reserve")))
    if not path(b).exists():
        eng=Engine(b,4096)
        prompts(eng,turns,original)
        seal.commit(path(b),record(b,original,stamp))
    table,_,digest=retrieve(b)
    print(b,len(table),digest,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("size",type=int,choices=(4,8))
    a.add_argument("--check",action="store_true")
    opts=a.parse_args()
    if opts.check:
        data=legacy(opts.size)
        print(len(grid(opts.size)),len(configs(opts.size)),checksum(data))
    else:
        run(opts.size)
