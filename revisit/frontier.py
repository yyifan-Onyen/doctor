"""Resource sensitivity of the original search, with fixed stopping histories."""
import argparse
from functools import lru_cache
import itertools
from statistics import mean
from . import policy
from .engine import RUN,cached,identity
from .expenditure import fetch,log
from .make import load
from .measure import compare,holm,summarize
from .record import public
from .search import SEEDS,SIZES,config_tuple,flat
from .seal import commit
from drsi.last_question import schedule

PARTS=(1.,1.5,None)
WIDTH=(2,4,6)
ARMS=("paired","hidden")
ROOT=RUN/"frontier"


def tags(cfg):
    return tuple(policy.tag(axis,v) for axis,views in zip(policy.AXES,cfg,strict=True) for v in views)


def path(b,arm,seed):
    return RUN/"search"/str(b)/f"evidence-{arm}-{seed}.json"


@lru_cache(None)
def cost(b,seed):
    base=log(b,"fit","base")
    assert len(base)==1280
    return sum(base[i]["input"]*8 for i in schedule(seed,len(base)))


@lru_cache(None)
def history(b,arm,seed):
    z=fetch(path(b,arm,seed))
    series=[dict(input=0,feedback=0,calls=0,cfg=policy.ORIGIN,round=0)]
    logs=iter(z["ledger"])
    for i,r in enumerate(z["rounds"]):
        prev=series[-1]
        assert config_tuple(r["origin"])==prev["cfg"]
        tokens=number=feedback=0
        while feedback<r["feedback"]:
            line=next(logs)
            ids=flat(line["groups"])
            assert line["feedback"]==len(ids)
            feedback+=len(ids)
            for tag in tags(line["cfg"]):
                data=log(b,line["split"],tag)
                tokens+=sum(data[q]["input"] for q in ids)
                number+=len(ids)
        assert feedback==r["feedback"]
        series.append(dict(input=prev["input"]+tokens,calls=prev["calls"]+number,
                           feedback=prev["feedback"]+feedback,cfg=config_tuple(r["end"]),round=i+1))
    assert next(logs,None) is None and series[-1]["feedback"]==z["feedback"]
    assert series[-1]["cfg"]==config_tuple(z["config"])
    return series


def select(b,arm,trial,scale,width):
    ceiling=None if scale is None else int(cost(b,trial)*scale)
    seq=history(b,arm,trial)
    permitted=[j for j in seq if ceiling is None or j["input"]<=ceiling]
    final=[z for z in permitted if len(tags(z["cfg"]))<=width][-1]
    z=permitted[-1]
    return dict(multiplier=scale,ceiling=ceiling,feedback=z["feedback"],input=z["input"],
                calls=z["calls"],rounds=z["round"],deploy=final["round"],width=len(tags(final["cfg"])),cfg=final["cfg"])


def series(b):
    result={}
    for scale,cap in itertools.product(PARTS,WIDTH):
        name=f"{scale}-{cap}"
        result[name]={}
        for arm,t in itertools.product(ARMS,SEEDS):
            z=select(b,arm,t,scale,cap)
            if scale is None and cap==6:
                assert z["cfg"]==history(b,arm,t)[-1]["cfg"]
            result[name][f"{arm}-{t}"]=z
    return result


def lock(b):
    quota=series(b)
    stamp=dict(orders=quota,program=identity(__file__),
               trials=[identity(str(path(b,a,t))) for a,t in itertools.product(ARMS,SEEDS)])
    commit(ROOT/f"stopping-{b}.json",stamp)
    return quota


def score_size(b,part):
    if part=="test":
        from .seal import finished
        assert finished(b)
    plan=lock(b)
    data=load(part)
    turns=list(map(public,data))
    readings=policy.read_columns(b,turns,part)
    terminal=cached(b,part,"end")
    @lru_cache(None)
    def run(cfg):
        dec=[policy.render(turn,v,cfg) for turn,v in zip(turns,readings,strict=True)]
        return summarize(data,dec,terminal)
    table={}
    @lru_cache(None)
    def contrast(configs):
        ref=dict(zip((f"{arm}-{t}" for arm,t in itertools.product(ARMS,SEEDS)),configs,strict=True))
        matches={k:run(v) for k,v in ref.items()}
        return {m:compare(matches,*ARMS,m) for m in ("joint","full","unsupported")}
    for setting,spec in plan.items():
        names=[f"{arm}-{t}" for arm,t in itertools.product(ARMS,SEEDS)]
        comp=contrast(tuple(spec[k]["cfg"] for k in names))
        values={}
        for arm in ARMS:
            avg={}
            for t in SEEDS:
                label=f"{arm}-{t}"
                z=spec[label]
                agg=run(z["cfg"])
                if setting=="None-6":
                    existing=fetch(RUN/"analysis"/part/str(b)/(label+".json"))
                    assert agg["decisions"]==existing["decisions"]
                avg[t]=dict(joint=agg["means"]["joint"],full=agg["means"]["full"],
                        unsupported=agg["means"]["unsupported"],**{k:z[k] for k in ("rounds","deploy","width","feedback","input")})
            values[arm]={key:mean(z[key] for z in avg.values()) for key in avg[SEEDS[0]]}
        table[setting]=dict(values=values,difference=comp)
    return table


def run(part):
    scores={str(b):score_size(b,part) for b in SIZES}
    corrected={}
    for setting in scores["4"]:
        pars=[scores[str(b)][setting] for b in SIZES]
        corrected[setting]=holm([p["difference"]["joint"]["p"] for p in pars])
        print(part,setting,*[
          (round(s["difference"]["joint"]["delta"]*100,2),
           tuple(round(s["values"][a]["width"],2) for a in ARMS)) for s in pars],flush=True)
    commit(ROOT/(part+".json"),dict(report=scores,holm_by_size=corrected))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("part",choices=("dev","test"))
    run(cli.parse_args().part)
