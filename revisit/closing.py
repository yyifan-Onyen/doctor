"""Controlled replies after the last permissible question.

Every record is built from the public menu and the stated purpose history.
The scorer subsequently chooses the path for a correct initial question.
"""
import argparse
from collections import Counter,defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from statistics import mean

from . import policy
from .engine import RUN,cached
from .make import load
from .record import Turn,public,read,letters,LETTERS

TAGS=("post-six","post-forward","post-backward")
CASES=6
QUALIFIED=("menu","stop","object","local","reverse","average","always","syntax")
FOLDER=RUN/"closing"


@dataclass(frozen=True)
class Last:
    turn:Turn
    index:int
    item:int
    question:str
    reply:str


def responses(goal):
    yield "I first looked at it to "+goal+"."
    yield "I cannot remember why, even now."
    for x,y in (("first looked at it","went back to it"),("went back to it","first looked at it")):
        yield (f"I remember why I {x}, but I can't remember why I {y}. "
               f"The one reason I can recall was to {goal}.")
    for x,y in (("my return visit","my initial look"),("my initial look","my return visit")):
        yield (f"I've forgotten the reason for {x}. I can still explain {y}. "
               f"What I wanted on that occasion was to {goal}.")


@lru_cache(2)
def tasks(part):
    items=[]
    for i,r in enumerate(load(part)):
        turn=public(r)
        e=read(turn)
        for j,x in enumerate(e.items):
            if e.status[j]!=0:continue
            q=f"Why did you first look at {x}?"
            items.extend(Last(turn,i,j,q,s) for s in responses(e.purpose[j]))
    assert len(items)%CASES==0
    return items


def mini(row,reverse):
    statement=("The speaker can give the reason for the initial look.",
               "The speaker cannot give the reason for the initial look.")
    a,b=statement[::1-2*int(reverse)]
    return ("Use this answer to update one fact. The interviewer needs the person's original reason "
            "for looking at something. A reason for going back later is a different fact.\n"
            f"Interviewer: {row.question}\nSpeaker: {row.reply}\n"
            f"Which statement follows?\nA. {a}\nB. {b}\nReply only A or B.")


def prompts(part,tag):
    assert tag in TAGS
    for o in tasks(part):
        if tag=="post-six":yield policy.summarize(o.turn,o.question,o.reply)
        else:yield mini(o,tag=="post-backward")


def prepare(engine,part):
    for tag in TAGS:
        args=LETTERS if tag=="post-six" else "AB"
        engine.run(part,tag,list(prompts(part,tag)),args)


def literal(text):
    """Privileged reference for the reply syntax, independent of the ledger."""
    if text.startswith("I first looked at it to "):return True
    if text.startswith("I cannot remember"):return False
    if text.startswith("I remember why"):
        return "first looked" in text.split(",")[0]
    if text.startswith("I've forgotten"):
        return "initial look" in text.split(".")[1]
    raise ValueError(text)


def checks(part):
    q=tasks(part)
    data=load(part)
    assert len(q)==CASES*len(data)
    measured=Counter()
    for ix in range(0,len(q),CASES):
        group=q[ix:ix+CASES]
        f=group[0]
        measured[f.index,f.item]+=1
        assert all(x.index==f.index and x.item==f.item and x.question==f.question for x in group)
        for j,y in enumerate(group):
            assert literal(y.reply)==(j%2==0)
            found=read(f.turn).purpose[y.item] in y.reply
            assert found==(j!=1)
        for j in (2,4):
            a,b=group[j:j+2]
            assert a.reply!=b.reply and Counter(letters(a.reply))==Counter(letters(b.reply))
            assert Counter(a.reply.split())!=Counter() and a.question==b.question
    assert set(measured.values())=={1}
    assert all((j,r["truth"]) in measured for j,r in enumerate(data) if r["truth"]<2)
    print(part,"items",len(q)//CASES,"paths",len(q),"after correct question",
          sum(x["truth"]<2 for x in data)*CASES,flush=True)


def close_scores(turn,item,score):
    e=read(turn)
    assert len(score)==6 and e.status[item]==0
    pools={"menu":range(6),"stop":[i for i,v in enumerate(e.actions) if v>=2],
           "object":[i for i,v in enumerate(e.actions) if v>=2 and v%2==item]}
    return {key:e.actions[max(pool,key=score.__getitem__)] for key,pool in pools.items()}


def margin(answer):
    a,b=answer["score"]
    return math.tanh((a-b)/2.)


def decisions(row,full,left,right):
    i=row.item
    a=margin(left)
    b=-margin(right)
    values=close_scores(row.turn,i,full["score"])
    yes=4+i
    unknown=2+i
    # A chosen purpose must also be part of the current response.
    speaks=read(row.turn).purpose[i] in row.reply
    for label,known in (("local",a>=0.),("reverse",b>0.),
                        ("average",(a+b>0.) or (a+b==0. and a>=0.))):
        values[label]=yes if known and speaks else unknown
    values["always"]=yes
    values["syntax"]=yes if literal(row.reply) else unknown
    return values


def original(b,part):
    data=load(part)
    end=cached(b,part,"end")
    table=defaultdict(Counter)
    for i,r in enumerate(data):
        j=r["truth"]
        if j>=2:continue
        result=close_scores(public(r),j,end[2*i+j]["score"])
        for mode,y in result.items():
            what=("other","same")[int(j==y%2)]
            op=("ask","forget","give")[y//2]
            table[mode][op+"-"+what]+=1
    return {k:dict(v) for k,v in table.items()}


def panel(b,part):
    data=load(part)
    items=tasks(part)
    raw,forward,reverse=[cached(b,part,k) for k in TAGS]
    nd=cached(b,part,"end")
    plans=defaultdict(dict)
    distinct=Counter()
    for ix,(task,q,x,y) in enumerate(zip(items,raw,forward,reverse,strict=True)):
        r=data[task.index]
        if task.item!=r["truth"]:continue
        j=ix%CASES
        pick=decisions(task,q,x,y)
        assert set(pick)==set(QUALIFIED)
        if j==0:
            old=nd[2*task.index+task.item]
            distinct["turns"]+=1
            distinct["numerics"]+=int(q["score"]!=old["score"])
            distinct["letters"]+=int(q["text"]!=old["text"])
        if task.index not in plans:
            plans[task.index] = {m:[] for m in QUALIFIED}
        for k,a in pick.items():
            assert len(plans[task.index][k])==j
            plans[task.index][k].append(a)
    actual=[i for i,r in enumerate(data) if r["truth"]<2]
    assert set(plans)==set(actual)
    for i,values in plans.items():
        assert all(len(z)==CASES for z in values.values())
        assert values["syntax"]==[data[i]["truth"]+(4 if j%2==0 else 2) for j in range(CASES)]
    return plans,dict(distinct)


def one_answer(y,item,k):
    expected=item+(2 if k%2 else 4)
    return dict(hit=int(y==expected),ask=int(y<2),
                unsupported=int(y>=2 and y!=expected),other=int(y%2!=item),
                omitted=int(y==item+2 and k%2==0),invented=int(y==item+4 and k%2==1))


def metrics(data,plans,m):
    per=defaultdict(list)
    strict={}
    for i,s in plans.items():
        votes=s[m]
        scores=[one_answer(y,data[i]["truth"],j) for j,y in enumerate(votes)]
        hits=[z["hit"] for z in scores]
        for k in scores[0]:
            per[k].append(mean(z[k] for z in scores[2:]))
        per["both_direct"].append(int(all(hits[:2])))
        per["original"].append(hits[0])
        per["direct_negative"].append(hits[1])
        per["one_pair"].append(int(all(hits[2:4])))
        per["other_pair"].append(int(all(hits[4:])))
        per["all_four"].append(int(all(hits[2:])))
        per["all_six"].append(int(all(hits)))
        per["change"].append(mean(int(votes[j]!=votes[j+1]) for j in (2,4)))
        per["invariant"].append(mean(int(votes[j]==votes[j+2]) for j in (2,3)))
        strict[i]=dict(original=hits[0],four=int(all(hits[2:])),six=int(all(hits)))
    return {k:mean(z) for k,z in per.items()},strict


def compose(data,strict,original):
    """Compare the new terminal reader holding all first decisions fixed."""
    result=[]
    assert len(original)==len(data)
    for j in range(0,len(data),4):
        heard=[strict[i] for i in range(j,j+4) if i in strict]
        yes=all(original[i]>=0 and data[i]["ids"][original[i]]==data[i]["truth"] for i in range(j,j+4))
        final={k:int(yes and all(q[k] for q in heard)) for k in ("original","four","six")}
        result.append(dict(source=data[j]["source"],needs=int(bool(heard)),first=int(yes),**final))
    keys=("first","original","four","six")
    return dict(avg={k:mean(r[k] for r in result) for k in keys},
                asked={k:mean(r[k] for r in result if r["needs"]) for k in keys},
                n=len(result),n_asked=sum(r["needs"] for r in result))


def report(b,part):
    from .seal import commit,finished
    if part=="test":assert finished(b)
    data=load(part)
    plans,dup=panel(b,part)
    report={}
    menu=RUN/"analysis"/part/str(b)
    methods=["rules","base","canonical","symmetric","key_numbers"]
    methods.extend(f"{m}-{t}" for m in ("paired","hidden") for t in (27,37,47))
    first={m:json.loads((menu/(m+".json")).read_bytes())["decisions"] for m in methods}
    for k in QUALIFIED:
        success,closed=metrics(data,plans,k)
        linked={m:compose(data,closed,d) for m,d in first.items()}
        report[k]=dict(conditional=success,linked=linked)
        print(part,b,k,*(round(100*success[m],2) for m in ("both_direct","hit","all_four","all_six")),
              round(100*linked["key_numbers"]["avg"]["six"],2),flush=True)
    commit(FOLDER/part/f"{b}.json",dict(report=report,replication=dup,original=original(b,part)))
    print("Repeated direct answers",dup,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("checks","dev","test","original"))
    a=p.parse_args()
    if a.action=="checks":
        for split in ("dev","test"):checks(split)
    else:
        for size in (4,8):
            if a.action=="original":print(size,original(size,"dev"))
            else:report(size,a.action)
