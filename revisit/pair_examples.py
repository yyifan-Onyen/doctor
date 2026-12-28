"""Local demonstrations from one-bit decisions with three controls.

This experiment uses no case identity at inference time. Identical normalized
passages share the same retrieval result even across distinct interviews.
"""

import argparse
import itertools
import math
import random
import re
from collections import Counter
from functools import lru_cache

from . import induction
from .engine import RUN, checksum, identity
from .fusion import localize
from .infer import key
from .make import load
from .record import public
from .search import SEEDS
from .seal import commit, finished, read

ROOT=RUN/"example-pairs"
ARMS=("nearest","linked","reordered","rewired")
COUNT=3
INTRO=("In each independent interview I saw two marked objects. I personally returned to one of them. "
       "Which one did I actually check twice? Follow my final claim. Do not count another person's action "
       "or something I merely considered. Choose A for red and B for blue.\n")
TOK=re.compile(r"[a-z]+|\d+")


def learn(b):
    turns,cols,values,history=induction.observe(b)
    dictionary,labels=induction.induction(turns,cols,values)
    previous=induction.learned(b)
    assert previous["dictionary"]==dictionary and previous["receipt"]==checksum(history)
    # Convert only the latent labels fitted from reward to the order of
    # appearance in the isolated passage. Do not consult the simulator.
    labeled=[]
    for t,y in zip(turns,labels,strict=True):
        xy=localize(t.opening,t.response)
        labeled.append((xy.account,int(y<0)^xy.who_flip))
    bank=[]
    for i in range(0,len(labeled),4):
        chunk=labeled[i:i+4]
        assert chunk[:2]==chunk[2:] and {r[1] for r in chunk}=={0,1}
        bank.append([t for t,z in sorted(chunk[:2],key=lambda x:x[1])])
    assert len(bank)==320 and len(set(itertools.chain(*bank)))==640
    return dict(source=identity(induction.filename(b)),feedback=len(history),rewards=checksum(history),examples=bank)


def filename(b,part,method,seed):
    assert b in (4,8) and part in ("dev","test") and method in ARMS and seed in SEEDS
    return ROOT/part/str(b)/f"{method}-{seed}.json"


def bankfile(b):
    return ROOT/f"examples-{b}.json"


def registry():
    return dict(
        size=[4,8], seeds=list(SEEDS), arms=list(ARMS), pairs=COUNT,
        bank={str(b):identity(bankfile(b)) for b in (4,8)},
        programs={p:identity(p) for p in ("revisit/pair_examples.py","drsi/examples.py","revisit/examples_report.py",
                                         "revisit/engine.py","revisit/fusion.py","revisit/induction.py","revisit/strong_rules.py")},
        key_readers=["demonstrated","parsed"], arithmetic=[False,True],
        eligibility="A completed sealed evaluation is necessary before fresh test predictions."
    )


@lru_cache(maxsize=10000)
def words(s):
    return tuple("NUM" if t.isdigit() else t for t in TOK.findall(s.lower()) if t not in {"red","blue"})


class Bank:
    def __init__(self,examples):
        self.n=len(examples)
        self.examples=examples
        self.count=[Counter(words(t)) for pair in examples for t in pair]
        n=2*self.n
        avg=sum(sum(c.values()) for c in self.count)/n
        df=Counter(k for c in self.count for k in c.keys())
        self.inv={}
        for i,c in enumerate(self.count):
            denom=1.2*(.25+.75*sum(c.values())/avg)
            for k,m in c.items():
                wt=math.log(1.+(n-df[k]+.5)/(df[k]+.5))*2.2*m/(m+denom)
                self.inv.setdefault(k,[]).append((i,wt))
        self.perms={}
        for seed in SEEDS:
            rng=random.Random(key("alternate-examples",seed))
            p=list(range(self.n))
            while any(i==k for i,k in enumerate(p)):
                rng.shuffle(p)
            self.perms[seed]=p

    @lru_cache(maxsize=3600)
    def scores(self,text):
        out=[0.]*(2*self.n)
        for k in sorted(set(words(text))):
            for i,v in self.inv.get(k,()):
                out[i]+=v
        return tuple(out)

    @lru_cache(maxsize=15000)
    def selected(self,text,mode,seed):
        score=self.scores(text)
        order=random.Random(key("example-ties",text,seed)).sample(range(self.n),self.n)
        if mode=="nearest":
            sides=[sorted(order,key=lambda i:-score[2*i+j])[:COUNT] for j in (0,1)]
        else:
            perm=self.perms[seed] if mode=="rewired" else range(self.n)
            lm=sorted(order,key=lambda i:-max(score[2*i],score[2*perm[i]+1]))[:COUNT]
            rm=[perm[i] for i in lm]
            if mode=="reordered":
                rm=rm[1:]+rm[:1]
            sides=[lm,rm]
        # Put the most similar pair closest to the end. The order of
        # answers is matched across all four modes for this exact input.
        toss=random.Random(key("example-side",text,seed))
        selected=[]
        for i in reversed(range(COUNT)):
            pair=[2*items[i]+z for z,items in enumerate(sides)]
            if toss.randrange(2):
                pair.reverse()
            selected.extend(pair)
        assert len(set(selected))==2*COUNT and sum(k%2 for k in selected)==COUNT
        return tuple(selected)

    def query(self,text,mode,seed):
        idx=self.selected(text,mode,seed)
        demos=[self.examples[n//2][n%2]+"\nAnswer: "+"AB"[n%2] for n in idx]
        request="\n\n".join([INTRO,*demos,"Now answer only A or B.\n"+text+"\nAnswer:"])
        return request,idx


@lru_cache(maxsize=2)
def bank(b):
    return Bank(read(bankfile(b))["examples"])


def verify(b,part):
    spec=registry()
    assert spec==read(ROOT/"plan.json")
    if part=="test":
        assert finished(b)
        assert (ROOT/f"dev-{b}.json").is_file()
    return checksum(spec)


@lru_cache(maxsize=6)
def texts(part):
    # Collapse by exact public text for deterministic inference. Order of
    # the surrounding evaluation set cannot change a retrieved example.
    rows=load(part)
    turns=list(map(public,rows))
    return tuple(localize(t.opening,t.response).account for t in turns)


def batch(b,part,mode,seed):
    items=list(dict.fromkeys(texts(part)))
    sources=bank(b)
    prompts,lookup=zip(*(sources.query(t,mode,seed) for t in items))
    return dict(text=checksum(items),prompts=checksum(prompts),order=checksum(lookup),n=len(items),
                seed=seed,method=mode,size=b,part=part,plan=checksum(registry())),prompts


def check(b):
    sources=bank(b)
    for text in dict.fromkeys(texts("dev")):
        for seed in SEEDS:
            seq={m:sources.selected(text,m,seed) for m in ARMS}
            assert len({tuple(i%2 for i in ids) for ids in seq.values()})==1
            assert set(seq["linked"])==set(seq["reordered"])
            for name in ("linked","reordered","rewired"):
                a=seq[name]
                assert all((a[j]//2==a[j+1]//2)==(name=="linked") for j in range(0,len(a),2))
    print(b,len(sources.examples),"paired demonstrations, order controls checked",flush=True)


def register():
    if not (ROOT/"plan.json").exists():
        assert not (RUN/"analysis"/"test").exists()
    for b in (4,8):
        commit(bankfile(b),learn(b))
        check(b)
    commit(ROOT/"plan.json",registry())
    print("registered",checksum(registry()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("register","verify"))
    args=p.parse_args()
    if args.action=="register":
        register()
    else:
        for b in (4,8):
            assert verify(b,"dev")
            check(b)

