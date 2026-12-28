"""Conditionally word the next question on public ShARC inputs.

The writer is shared across all frozen decisions at its model size. It is
never given decision labels, metadata or questions from another example
at evaluation. An answer-only version of a dialogue is generated locally.
"""
from dataclasses import replace
from functools import lru_cache
import random

from . import sharc as d, sharc_code as base
from .engine import checksum

ROOT=d.ROOT/"wording"
N=4200
SEED=27
SELECT=14827
ARMS=("frozen","write","blank","reversed","no-rule")
LIMIT=64
PROMPT=(
    "Write the next short yes-or-no question to clarify the user's case under the supplied rule. "
    "Use the wording of the relevant condition. Ask for one fact that is still needed, "
    "without repeating earlier questions. Address the user directly. Return only the question."
)


def write(turn,arm="write"):
    assert type(turn) is d.Turn and arm in ARMS
    t=turn
    if arm=="no-rule":
        t=replace(turn,rule="(withheld)")
    if t.history:
        question,value=t.history[-1]
        if arm=="blank":
            t=replace(t,history=(*t.history[:-1],(question,"(withheld)")))
        elif arm=="reversed":
            t=t.branch(d.LABELS[1-t.observed()])
    return PROMPT+"\n\n"+base.body(t,False)+"\n\nNext question"


@lru_cache(None)
def supervised():
    eligible=[x for x in d.records("train") if x.outcome==2]
    assert len(eligible)==6804 and len({r.question.strip() for r in eligible})==1044
    draw=random.Random(SELECT).sample(eligible,N)
    assert len({r.uid for r in draw})==N and N+28560<=32768
    rows=tuple((write(x.turn),x.question.strip()) for x in draw)
    assert all(q and not q.lower() in ("yes","no","irrelevant","more") for t,q in rows)
    assert not any("<|" in x for pair in rows for x in pair)
    return rows


def prompts(part,arm):
    assert part in ("dev","test") and arm in ARMS
    turns=d.public(part)
    texts={}
    order=[]
    for turn in turns:
        prompt=write(turn,arm)
        order.append(texts.setdefault(prompt,len(texts)))
    assert not any("<|" in text for text in texts)
    return list(texts),order


def test():
    rows=supervised()
    assert len(rows)==N
    texts={arm:prompts("dev",arm) for arm in ARMS}
    assert texts["frozen"]==texts["write"]
    c=d.records("dev")
    for i,r in enumerate(c):
        for name,(q,order) in texts.items():
            assert q[order[i]]==write(r.turn,name)
    for i,j in d.siblings(c)[0]:
        for name in ("write","reversed"):
            assert write(c[i].turn,name)!=write(c[j].turn,name)
        assert write(c[i].turn)==write(c[j].turn,"reversed")
        assert write(c[j].turn)==write(c[i].turn,"reversed")
        assert write(c[i].turn,"blank")==write(c[j].turn,"blank")
    print(N,checksum(rows),len({q for _,q in rows}),{k:len(q) for k,(q,_) in texts.items()})


if __name__=="__main__":
    test()
