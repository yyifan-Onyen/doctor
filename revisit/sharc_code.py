"""Encode the states of a one-step reply table as one-token labels.

When only one reply has an observed action, the other cell stays missing.
The test interface exposes neither the existence nor the label of a sibling.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import argparse
import random
import string

import numpy as np

from . import sharc as data
from .engine import checksum

SINGLE = "direct"
SEPARATE = "separate"
PAIRED = "coupled"
RANDOM = "shuffled"
ARMS = (SINGLE,SEPARATE,PAIRED,RANDOM)
AXIS = tuple(range(4))
CELLS = tuple((i,None) for i in AXIS)+tuple((None,i) for i in AXIS)+tuple(product(AXIS,repeat=2))
ALPHABET = string.ascii_uppercase[:len(CELLS)]
assert len(set(CELLS))==len(ALPHABET)==24

DIRECTIONS = (
    "Use the rule and the dialogue to decide what to do next.\n"
    "A: answer Yes. B: answer No. C: ask a follow-up because information is missing. "
    "D: the rule is irrelevant to the original question."
)

TABLE = (
    "The last follow-up has two possible replies. Give the next actions as one code. "
    "The first entry is for Yes, the second for No. A dash is unrecorded.\n"
    "Yes only: A=A- B=B- C=C- D=D-. No only: E=-A F=-B G=-C H=-D.\n"
    "Both: I=AA J=AB K=AC L=AD M=BA N=BB O=BC P=BD Q=CA R=CB S=CC T=CD U=DA V=DB W=DC X=DD."
)


def body(turn,omit):
    assert type(turn) is data.Turn
    pieces=["Rule\n"+turn.rule, "Question\n"+turn.question]
    if turn.scenario.strip():
        pieces.append("Background\n"+turn.scenario)
    if turn.history:
        history=turn.history[:-1] if omit else turn.history
        if history:
            pieces.append("Dialogue\n"+"\n".join(f"Q: {q}\nReply: {v}" for q,v in history))
        if omit:
            pieces.append("Last follow-up\n"+turn.history[-1][0])
    return "\n\n".join(pieces)


def prompt(turn,arm):
    assert arm in ARMS
    masked=bool(turn.history) and arm!=SINGLE
    directive=TABLE+"\nReturn one code only." if masked else "Return one action letter only."
    return f"{DIRECTIONS}\n\n{body(turn,masked)}\n\n{directive}"


def position(turn,arm):
    return turn.observed() if arm!=SINGLE and turn.history else None


def graph(ts,ys):
    # Include duplicate records when they all agree. Peers are identified
    # solely by equality of the visible prefix and the last question.
    known=defaultdict(lambda:[set(),set()])
    for t,v in zip(ts,ys,strict=True):
        if t.history:
            known[t.branch("Yes")][t.observed()].add(v)
    out={}
    for i,t in enumerate(ts):
        if not t.history:continue
        choices=known[t.branch("Yes")]
        if all(len(x)==1 for x in choices):
            out[i]=tuple(next(iter(a)) for a in choices)
            assert out[i][t.observed()]==ys[i]
    return out


def scramble(ts,ys,links,seed):
    cells=defaultdict(list)
    rng=random.Random(seed*3737)
    for i in sorted(links):
        cells[(ts[i].observed(),ys[i])].append(i)
    revised={}
    for (side,observed),rows in sorted(cells.items()):
        assert len(rows)>1
        rng.shuffle(rows)
        jump=rng.randrange(1,len(rows))
        for i,j in zip(rows,rows[jump:]+rows[:jump],strict=True):
            assert i!=j
            other=links[j]
            assert other[side]==observed
            revised[i]=other
    assert Counter(revised.values())==Counter(links.values())
    return revised


@dataclass(frozen=True)
class Example:
    text:str
    output:str
    observations:int
    role:int|None


@lru_cache(maxsize=4)
def training(arm,trial):
    assert arm in ARMS and trial in data.TRIALS
    rows=data.records("train")
    ts=tuple(r.turn for r in rows)
    ys=tuple(r.outcome for r in rows)
    pairs=graph(ts,ys) if arm in (PAIRED,RANDOM) else {}
    if arm==RANDOM:
        pairs=scramble(ts,ys,pairs,trial)
    result=[]
    for i,t in enumerate(ts):
        role=position(t,arm)
        observed=ys[i]
        if role is None:
            label=data.LETTERS[observed]
        else:
            option=pairs.get(i, (observed,None) if role==0 else (None,observed))
            assert option[role]==observed
            label=ALPHABET[CELLS.index(option)]
        result.append(Example(prompt(t,arm),label,1+int(i in pairs),role))
    assert len(result)==len(rows)==21890
    assert sum(r.observations for r in result)<=32768
    return tuple(result)


def report():
    for trial in data.TRIALS:
        lookup={}
        for arm in ARMS:
            rows=training(arm,trial)
            descriptor=dict(n=len(rows),assignments=sum(e.observations for e in rows),
                            distinct=len({r.text for r in rows}),brief=checksum([x.output for x in rows]))
            print(trial,arm,descriptor,flush=True)
            lookup[arm]=rows
        correct=lookup[PAIRED]
        shuffle=lookup[RANDOM]
        assert all(q.text==r.text==p.text for q,r,p in zip(correct,shuffle,lookup[SEPARATE],strict=True))
        assert Counter(q.output for q in correct)==Counter(q.output for q in shuffle)
        print("changed targets",sum(q.output!=r.output for q,r in zip(correct,shuffle,strict=True)))


def distribution(logits,side):
    """Condition the predicted training state on annotation for the active side."""
    x=np.array(logits,dtype=float)
    if side is None:
        z=x[:4]
        f=np.exp(z-z.max())
        return f/f.sum()
    assert side in (0,1) and x.shape==(24,) and np.isfinite(x).all()
    weights=np.exp(x-x.max())
    counts=weights[side*4:side*4+4]+weights[8:].reshape(4,4).sum(axis=1-side)
    return counts/counts.sum()


def test():
    for u in data.public("dev"):
        if u.history:
            assert prompt(u.branch("Yes"),PAIRED)==prompt(u.branch("No"),PAIRED)
            assert prompt(u.branch("Yes"),SINGLE)!=prompt(u.branch("No"),SINGLE)
        else:
            assert prompt(u,SINGLE)==prompt(u,RANDOM)
    rng=np.random.default_rng(129)
    for _ in range(50):
        x=rng.normal(size=24)
        for j in (0,1):
            p=distribution(x,j)
            gold=np.zeros(4)
            for (a,b),z in zip(CELLS,x,strict=True):
                key=(a,b)[j]
                if key is not None:gold[key]+=np.exp(z)
            np.testing.assert_allclose(p,gold/gold.sum(),atol=1.e-11)
    print("all prompt and single-pass marginalization checks passed")


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("mode",choices=("train","test"))
    (report if arg.parse_args().mode=="train" else test)()
