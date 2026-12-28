"""Development-only sanity tests on the final-answer task."""

from collections import Counter
import numpy as np

from . import recall_frames as f,recall_modes as model,recall_stats as stats
from . import recall_lock as lock,swap_state as data
from . import seal
from .engine import checksum
from .infer import key

TEST={
 "x":"I recall why I made PHASEX but nothing about PHASEY. I wanted to GOAL.",
 "both":"For PHASEX just as for PHASEY I know I wanted to GOAL.",
 "neither":"I might have wanted to GOAL, but I recall no reason for PHASEX or PHASEY.",
}


def sample():
    pool=[]
    for i in range(32*4):
        category=f.UNITS[i%4]
        txt=TEST[category]
        assert f.clean(txt)==txt
        pool.append(dict(state=category,frame=txt,n=i))
    assert f.clean(TEST["x"].replace("PHASEX","my PHASEX")) is None
    assert f.clean(TEST["both"]+" Later.") is None
    assert f.clean(TEST["neither"].replace("GOAL","")) is None
    cohort=f.partition(pool,lambda r:True)
    assert len(cohort)==128
    assert len(f.partition(pool,lambda r:r["n"]!=1))==96
    for ix,item in enumerate(cohort):
        values={}
        for i in (0,1):
            for j in (0,1):
                reply=f.expand(item["frame"],f.REASON,i,j)
                assert model.move(reply)==f.expand(item["frame"],f.REASON,i,1-j)
                for name in f.JUDGES:
                    prompt,idx=f.judge_prompt(name,reply)
                    assert reply in prompt and sorted(idx)==[0,1,2,3]
                state=f.expected(item["state"],j)
                assert state in range(4)
                assert stats.when_known(item["state"])[2*i+j]==model.BITS[state,0]
                values[i,j]=state
        assert f.complies(item,{item["n"]:list(values.values())})
    return cohort


def check(tag,txt):
    n=2 if tag in model.READS[:2] else 4
    return np.random.default_rng(key("dry",tag,txt)).normal(size=n)


def development(people):
    # Use four repetitions of the original development set for shape tests.
    # The full pipeline never uses this replication as evidence.
    rows=data.corpus("dev")*4
    ix=model.grid(rows,dict(screened=people,raw=people))
    assert all(len(v)==len(set(v))>0 for v in ix.values())
    matrices=[]
    for b in stats.SIZES:
        z=seal.read(stats.first.HERE/f"actions-{b}-dev.json")
        identifiers=stats.first.group(z)
        answers={t:np.array([z[m]*4 for m in identifiers[t]]) for t in stats.TRAVEL}
        cube=[]
        for i,entry,requests in model.examples(rows,people):
            first=4*i
            picks={k:v[:,first:first+4] for k,v in answers.items()}
            pred,regret=stats.score_reply(requests,check)
            local={(j-first,x):a for (j,x),a in pred.items()}
            outcome=stats.evaluate(rows[first:first+4],picks,local,entry["state"])
            if local:
                assert outcome[:,model.COLUMNS.index("Always"),4,0].sum()==(len(stats.TRAVEL) if entry["state"]=="both" else 0)
                if entry["state"]!="x":
                    assert outcome[:,model.COLUMNS.index("Opposite"),4,0].sum()==0
                assert min(regret)>=-1e-10
            cube.append(outcome)
        x=np.stack(cube)
        assert np.array_equal(x[:,:,6],x[:,:,9])
        matrices.append(x.reshape((-1,8,*x.shape[1:])).sum(1))
    full=np.stack(matrices,axis=1)
    assert full.shape==(len(people)//8,2,len(stats.TRAVEL),len(model.COLUMNS),len(stats.METRICS),2)
    z=stats.estimate(full)
    assert all(np.isfinite(z["rates"]).flat)
    assert len(z["contrasts"]["main"]["values"])==12
    assert len(z["contrasts"]["secondary"]["values"])==36
    return checksum(z)


def main():
    model.test()
    templates=sample()
    assert Counter(x["state"] for x in templates)==Counter({"x":64,"both":32,"neither":32})
    print("Test remapping and block inference",development(templates),flush=True)
    print("Proposed design",checksum(lock.description()),flush=True)


if __name__=="__main__":
    main()
