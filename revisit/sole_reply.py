"""One supervision token per two-sided training prefix.

The observed direction is assigned by a seed, before accessing labels.
We intervene only on the opposite entry. No prefixes are repeated.
"""
from collections import Counter
from functools import lru_cache
import random

from . import sharc as data, sharc_code as code
from .engine import checksum

ROOT=data.ROOT/"one-row"
ARMS=("linked","copied","omitted")
N=3333


def corpus():
    records=data.records("train")
    pairs,ambiguous=data.siblings(records)
    assert len(pairs)==N
    turns=[records[i].turn for i,_ in pairs]
    assert all(t.observed()==0 for t in turns)
    assert all(t.branch("No")==records[j].turn for t,(_,j) in zip(turns,pairs,strict=True))
    text=tuple(code.prompt(x,code.PAIRED) for x in turns)
    assert len(set(text))==N
    return records,tuple(pairs),text


def draw(trial):
    # No labels, prefix or identity enter the orientation lottery.
    assert trial in data.TRIALS
    rng=random.Random(140507+trial)
    return tuple(rng.randrange(2) for _ in range(N))


@lru_cache(None)
def examples(trial):
    side=draw(trial)
    rows,pairs,text=corpus()
    factual=[rows[ij[k]] for k,ij in zip(side,pairs,strict=True)]
    y=[x.outcome for x in factual]
    turns=[x.turn for x in factual]
    targets={i:(rows[left].outcome,rows[right].outcome)for i,(left,right) in enumerate(pairs)}
    assert all(t.observed()==s and code.prompt(t,code.SEPARATE)==u
               for s,t,u in zip(side,turns,text,strict=True))
    donor=code.scramble(turns,y,targets,trial)
    assert Counter(donor.values())==Counter(targets.values())
    groups=Counter(zip(side,y,strict=True))
    assert len(groups)==6 and min(groups.values())>1
    single={i:((v,None) if s==0 else (None,v))for i,(v,s) in enumerate(zip(y,side,strict=True))}
    output={}
    for arm,values in zip(ARMS,(targets,donor,single),strict=True):
        result=[]
        for i,a in enumerate(text):
            pair=values[i]
            s=side[i]
            assert pair[s]==y[i] and ((pair[1-s] is None)==(arm=="omitted"))
            result.append(code.Example(a,code.ALPHABET[code.CELLS.index(pair)],1+(arm!="omitted"),s))
        output[arm]=tuple(result)
    return output


def training(arm,t):
    return examples(t)[arm]


def inventory(t):
    linked,permuted,single=(training(m,t) for m in ARMS)
    prompts=tuple(x.text for x in linked)
    lab=[Counter(x.output for x in rows) for rows in (linked,permuted,single)]
    assert all(tuple(x.text for x in cohort)==prompts for cohort in (permuted,single))
    assert lab[0]==lab[1] and sum(lab[1].values())==sum(lab[2].values())==N
    assert not set(lab[0])&set(lab[2])
    return dict(n=N,prompt=checksum(prompts),side=checksum(draw(t)),yes=draw(t).count(0),
                changed=sum(x.output!=z.output for x,z in zip(linked,permuted,strict=True)),
                targets=[dict(row) for row in lab],assigned=[sum(x.observations for x in cohort)
                for cohort in (linked,permuted,single)])


if __name__=="__main__":
    for t in data.TRIALS:
        print(t,inventory(t))

