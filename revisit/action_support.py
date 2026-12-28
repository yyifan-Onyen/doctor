"""Measure whether scoring discovers positive actions on both worlds."""

import argparse
from collections import Counter
import math
from statistics import mean

from .engine import RUN, cached, checksum, identity
from .make import load
from .record import grade, LETTERS, public, read
from .search import SEEDS
from .seal import commit, read as read_json

ROOT=RUN/"support-audit"
POINTS=(16,32,64,96,128)
ARMS=("menu","fused","target")
METHODS=("sft","grpo")


def observe(b,method,arm,trial):
    from drsi.last_question import schedule

    rows=load("fit")
    folder=RUN/"adaptation"/(f"{method}-{b}-{trial}"+("-"+arm if arm!="menu" else ""))
    seq=schedule(trial,len(rows))
    if method=="sft":
        log=read_json(folder/"pool.json")
        spec=read_json(folder/"spec.json")
        assert spec["pool_hash"]==checksum(log)
    else:
        log=[v for j in range(128) for v in read_json(folder/f"draw-{j:03d}.json")["samples"]]
    assert len(log)==32768
    if arm=="menu":
        alphabet=LETTERS
        actions=[dict(zip(alphabet,range(len(alphabet))))]*len(rows)
    else:
        from .fusion import letter_index,question

        alphabet="AB"
        actions=[]
        for d in rows:
            t=public(d)
            q=question(t,arm)
            actions.append({c:read(t).legal()[letter_index(q.orient,c)] for c in alphabet})
    positive=set()
    acquired=set()
    mixed=Counter()
    all_pairs=set()
    history=[]
    for j,idx in enumerate(seq):
        subset=log[j*8:(j+1)*8]
        for i,c,y,*_ in subset:
            assert i==idx and c in alphabet and grade(rows[i],actions[i][c])["hit"]==y
            acquired.add((i,c))
            if y:
                positive.add(i)
        state=tuple(sorted({r[2] for r in subset}))
        assert state in ((0,),(1,),(0,1))
        mixed[state]+=1
        if len(state)==2:
            all_pairs.add(idx)
        if j%32!=31 or (j+1)//32 not in POINTS:
            continue
        patterns=Counter("".join(str(int(k+q in positive)) for q in range(4)) for k in range(0,len(rows),4))
        assert sum(patterns.values())==320
        coverage=Counter()
        for flag,n in patterns.items():
            if "1" not in flag:
                label="absent"
            elif flag=="1111":
                label="all_four"
            elif "1" not in flag[:2] or "1" not in flag[2:]:
                label="one_world"
            elif any(flag[i]==flag[i+2]=="1" for i in range(2)):
                label="matched"
            else:
                label="diagonal"
            coverage[label]+=n
        assert sum(coverage.values())==320
        history.append(dict(updates=(j+1)//32,positive=len(positive),actions=len(acquired),
                            physical=8*(j+1), mixed=mixed[0,1], prompts_mixed=len(all_pairs),
                            failed=mixed[0,], passed=mixed[1,], table=dict(patterns),
                            coverage={k:coverage[k] for k in ("absent","one_world","diagonal","matched","all_four")}))
    assert history[-1]["mixed"]+history[-1]["failed"]+history[-1]["passed"]==4096
    if method=="sft":
        assert spec["unique"]==len(positive)
    return dict(b=b,method=method,arm=arm,trial=trial,program=identity(__file__),checkpoints=history,
                records=checksum(log))


def expected(b,t):
    """A pre-training prediction under independent draws from the frozen menu."""
    from drsi.last_question import schedule

    rows=load("fit")
    reps=Counter(schedule(t,len(rows)))
    columns=cached(b,"fit","base")
    ps=[]
    for i,(r,col) in enumerate(zip(rows,columns,strict=True)):
        scores=col["score"]
        w=[math.exp(v-max(scores)) for v in scores]
        y=[grade(r,c)["hit"] for c in LETTERS]
        assert sum(y)==1
        p=w[y.index(1)]/sum(w)
        ps.append(1-(1-p)**(8*reps[i]))
    return dict(prompts=sum(ps),complete=sum(math.prod(ps[i:i+4]) for i in range(0,len(ps),4)))


def run(b,arm):
    for method in METHODS:
        records=[observe(b,method,arm,t) for t in SEEDS]
        for d in records:
            if method=="sft" and arm=="menu":
                d["independent"]=expected(b,d["trial"])
            commit(ROOT/f"{arm}-{method}-{b}-{d['trial']}.json",d)
        last=[v["checkpoints"][-1] for v in records]
        names=list(last[0]["coverage"])
        print(b,arm,method,"different prompts, mixed, "+" ".join(names),
              round(mean(h["positive"] for h in last),2),round(mean(h["mixed"] for h in last),2),
              *[round(mean(h["coverage"][k] for h in last),2) for k in names])
        if method=="sft" and arm=="menu":
            print("expected",*[round(mean(d["independent"][k] for d in records),2) for k in ("prompts","complete")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arms",nargs="*")
    a=p.parse_args()
    for name in a.arms or ARMS:
        assert name in ARMS
        for b in (4,8):
            run(b,name)

