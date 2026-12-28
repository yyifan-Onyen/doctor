"""Factor the end-to-end indicator into first-step and conditional successes.

No response can earn full credit after a wrong first action. After a correct
first action the response to follow is uniquely determined by the source.
We also route all chosen actions and check this equivalence directly.
"""
from argparse import ArgumentParser
from collections import defaultdict
import itertools
import numpy as np

from . import probe_results as first
from . import recall_frames as f,recall_modes as model
from . import swap_state as data,seal
from .record import read,public,grade
from .engine import cached,checksum,identity

SPLIT="post-phase-768"
OUT=f.ROOT/"results"
SIZES=(4,8)
TRAVEL=(first.PRIMARY,first.BASE,"resolve-cues-scalars","resolve-vocabulary","structured")
PATHS=tuple(itertools.product(TRAVEL,model.COLUMNS))
FOCUS=(first.PRIMARY,model.TARGET)
MAIN=((first.PRIMARY,model.BASE),(first.BASE,model.BASE))
SECONDARY=((first.PRIMARY,"Single state"),(first.PRIMARY,"Marginal"),
           (first.PRIMARY,"Opposite"),(first.BASE,model.TARGET),
           ("resolve-cues-scalars",model.TARGET),("resolve-vocabulary",model.TARGET))
METRICS=("initial","full","exposed","error","pair","false","miss","flip","stable")
DRAWS=20000
RNG=38219


def predictions(b,records,chosen):
    index=model.grid(records,chosen)
    answers={}
    for tag in model.READS:
        values=cached(b,SPLIT,tag)
        assert len(values)==len(index[tag])
        answers[tag]={p:v["score"] for p,v in zip(index[tag],values,strict=True)}
    return lambda k,text:answers[k][text]


def openings(b):
    z=seal.read(first.path(b,"reserve"))
    result=seal.read(first.HERE/f"actions-{b}-reserve.json")
    assert checksum(result)==z["choices"]
    names=first.group(result)
    return {k:np.array([result[m] for m in names[k]],int) for k in TRAVEL},checksum(z)


def score_reply(cases,lookup):
    """Make all closing decisions without access to the first action or truth."""
    actual={}
    marginal=[]
    for key,series in cases.items():
        outputs=[]
        for i,r in enumerate(series):
            prediction,diag=model.policy(r,lookup)
            outputs.append([prediction[k] for k in model.COLUMNS])
            if i%2:
                assert pending["side"]!=diag["side"] and pending["probability"]==diag["probability"]
                posterior=np.array(diag["probability"])
                pair=[outputs[-2],outputs[-1]][::1-2*pending["side"]]
                index=model.COLUMNS.index("Joint")
                x,y=[int(h[index]) for h in pair]
                assert posterior[model.INVERSE[x,y]]==posterior.max()
                marginal.append(diag["regret"])
            else:
                pending=diag
        actual[key]=np.array(outputs,dtype=bool).T
    return actual,marginal


def when_known(state):
    return np.array([f.expected(state,j%2) in (0,2) for j in range(4)])


def evaluate(entries,start,answers,state):
    # rows x first readers x post choices
    correct=when_known(state)
    targets=np.array([r["truth"] for r in entries],int)
    C=len(model.COLUMNS)
    arr=np.zeros((len(TRAVEL),C,len(METRICS),2),float)
    pairs=[]
    decision_hits=np.ones((4,C,4),bool)
    for i,y in enumerate(targets):
        if y<2:
            output=answers[i,int(y)]
            decision_hits[i]=(output==correct)
            pairs.append(output)
    closed=decision_hits.all((0,2))
    oracle=np.stack(pairs) if pairs else np.empty((0,C,4),bool)
    asked=len(oracle)>0
    if asked:
        assert len(oracle) in (2,4)
        assert np.all(oracle[::2]==oracle[1::2])
    for k,reader in enumerate(TRAVEL):
        chosen=start[reader]
        # Only readers selecting a legal action are included here.
        actions=np.array([[r["ids"][t] for t,r in zip(run,entries,strict=True)] for run in chosen])
        assert all(ch in read(public(r)).legal() for run in chosen for ch,r in zip(run,entries,strict=True))
        mask=actions==targets
        solved=mask.all(1)
        per=solved[:,None]*closed[None,:]
        # Route independently through the reply for the question actually chosen.
        valid=np.empty((len(chosen),4,C,4),bool)
        for w,run in enumerate(chosen):
            for i,(r,t) in enumerate(zip(entries,run,strict=True)):
                action=actions[w,i]
                assert grade(r,int(t))["hit"]==mask[w,i]
                terminal=np.full((C,4),action)
                if action<2:
                    terminal=np.where(answers[i,int(action)],4+action,2+action)
                target=targets[i]
                wanted=np.where(correct,4+target,2+target) if target<2 else np.full(4,target)
                valid[w,i]=(terminal==wanted)
                if not mask[w,i]:
                    assert not valid[w,i].any()
        assert np.array_equal(per,valid.all((1,3)))
        hit=per.mean(0)
        err=1.-valid.mean((0,1,3))
        values={
            "initial":(solved.mean(),1),"full":(hit,1),"exposed":(hit*asked,asked),
            "error":(err,1),"pair":(closed*asked,asked),
            "false":((oracle&~correct).sum((0,2)),len(oracle)*(~correct).sum()),
            "miss":((~oracle&correct).sum((0,2)),len(oracle)*correct.sum()),
            "flip":(hit*(state=="x"),state=="x"),
            "stable":(hit*(state!="x"),state!="x"),
        }
        assert tuple(values)==METRICS
        for j,(n,d) in enumerate(values.values()):
            arr[k,:,j,0]=n
            arr[k,:,j,1]=d
        assert np.all(hit<=solved.mean()+1.e-10)
    return arr


def size(b):
    from . import recall_lock as lock
    final=lock.complete()
    cases=f.selected(lock.verify())
    records=data.corpus("reserve")
    actions,initial=openings(b)
    assert all(v.shape[1]==4*768 for v in actions.values())
    lookup=predictions(b,records,cases)
    results={}
    for view in model.VIEWS:
        table=[]
        flags=[]
        regret=[]
        source=[]
        for group,spec,prompts in model.examples(records,cases[view]):
            low=4*group
            turns=records[low:low+4]
            ready={k:v[:,low:low+4] for k,v in actions.items()}
            forecasts,loss=score_reply(prompts,lookup)
            local={(i-low,j):v for (i,j),v in forecasts.items()}
            table.append(evaluate(turns,ready,local,spec["state"]))
            source.append(group)
            flags.append(spec["state"])
            regret.extend(loss)
        total=np.stack(table)
        assert total.shape==(len(source),len(TRAVEL),len(model.COLUMNS),len(METRICS),2)
        assert (total[...,0]<=total[...,1]+1.e-10).all()
        assert np.array_equal(total[:,:,6],total[:,:,9])
        blocks=total.reshape((-1,8,*total.shape[1:])).sum(1)
        assert np.all(blocks.sum(0)[...,1]>0)
        assert len(set(source))==len(source)
        out=dict(groups=source,types=flags,regret=list(map(float,regret)),blocks=blocks.tolist(),
                 full=total[...,1,0].tolist())
        results[view]=out
    obj=dict(stage=final,size=b,initial=initial,views=results,program=identity(__file__))
    seal.commit(OUT/f"readout-{b}.json",obj)
    print("Read",b,checksum(obj),flush=True)


def means(counts):
    # sizes, paths, statistics
    return (100.*counts[...,0]/counts[...,1]).reshape((*counts.shape[:-5],2,len(PATHS),len(METRICS)))


def contrast(values):
    out={"main":{},"secondary":{}}
    for i,b in enumerate(SIZES):
        for name,control_ids,measures in (
                ("main",MAIN,("full","exposed","error")),
                ("secondary",SECONDARY,("full","flip","stable"))):
            for r,c in control_ids:
                v=values[...,i,PATHS.index(FOCUS),:]-values[...,i,PATHS.index((r,c)),:]
                for m in measures:
                    out[name][f"{b}/{r}/{c}/{m}"]=v[...,METRICS.index(m)]
    return out


def estimate(cube):
    rng=np.random.default_rng(RNG)
    obs=means(cube.sum(0))
    points=contrast(obs)
    # Preserve opportunity strata. Within a stratum each eight-source block
    # has the same 4:2:2 assignment to the authored states.
    keys=cube[:,0,0,0,METRICS.index("exposed"),1]
    assert set(keys)=={0,8}
    assert len(cube)%4==0 and all(len(set(keys[j::4]))==1 for j in range(4))
    strata=[np.arange(j,len(cube),4) for j in range(4)]
    # Keep the counts in all four availability strata fixed.
    N=len(cube)
    draws=defaultdict(list)
    for _ in range(DRAWS//200):
        w=np.zeros((200,N))
        for idx in strata:
            w[:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=200)
        totals=(w@cube.reshape(N,-1)).reshape((200,*cube.shape[1:]))
        assert (totals[...,1]>0).all()
        simulated=contrast(means(totals))
        for k,v in simulated.items():
            draws[k].append(np.column_stack(list(v.values())))
    results={}
    for label,n in (("main",12),("secondary",36)):
        vectors=np.vstack(draws[label])
        shift=np.array(list(points[label].values()))
        assert vectors.shape==(DRAWS,n)
        sd=vectors.std(0,ddof=1)
        dist=np.divide(abs(vectors-shift),sd,out=np.zeros_like(vectors),where=sd>1.e-10)
        limit=float(np.quantile(dist.max(1),.95,method="higher"))
        rows={k:[float(p),float(p-limit*d),float(p+limit*d)] if d>1.e-10 else [float(p),None,None]
              for k,p,d in zip(points[label],shift,sd,strict=True)}
        results[label]=dict(k=n,critical=limit,values=rows)
    assert np.isfinite(obs).all()
    return dict(rates=obs.tolist(),contrasts=results)


def combine():
    from . import recall_lock as lock
    stamp=lock.complete()
    docs=[seal.read(OUT/f"readout-{b}.json") for b in SIZES]
    for b,r in zip(SIZES,docs,strict=True):
        assert r["program"]==identity(__file__) and r["size"]==b and r["stage"]==stamp
        assert r["initial"]==checksum(seal.read(first.path(b,"reserve")))
    stats={}
    for view in model.VIEWS:
        pair=[x["views"][view] for x in docs]
        assert pair[0]["groups"]==pair[1]["groups"] and pair[0]["types"]==pair[1]["types"]
        blocks=np.array([z["blocks"] for z in pair]).swapaxes(0,1)
        metrics=estimate(blocks)
        stats[view]=metrics
        print(view,"sources",len(pair[0]["groups"]))
        for j,b in enumerate(SIZES):
            print("mean model regret",b,float(np.mean(pair[j]["regret"])))
            for k in (FOCUS,*MAIN,*SECONDARY):
                print(b,k,[round(v,3) for v in metrics["rates"][j][PATHS.index(k)]])
        for tag,v in metrics["contrasts"]["main"]["values"].items():print(tag,v)
    summary=dict(plan=stamp,files=[checksum(z) for z in docs],views=stats,metrics=METRICS,paths=PATHS,
                 model=f.selected(lock.verify())["report"])
    seal.commit(OUT/"analysis.json",summary)
    print(checksum(summary))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("mode",choices=("read","report"))
    p.add_argument("--size",type=int,choices=SIZES)
    config=p.parse_args()
    if config.mode=="read":
        size(config.size)
    else:
        combine()
