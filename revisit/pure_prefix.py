"""All possible first predictions of a greedy decision list without training errors.

Use integers as sets of training examples. An expert j has a set G of correct
answers and a disjoint set B of errors. At covered set S it can be appended
iff B is contained in S and G is not. Eligibility policies that depend on
remaining support are deliberately excluded.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import random


@dataclass(frozen=True)
class Rule:
    name: str
    good: int
    bad: int

    def __post_init__(self):
        assert self.good>=0 and self.bad>=0 and not self.good & self.bad

    def eligible(self,seen):
        return not self.bad & ~seen and self.good & ~seen


def closure(rules, protect=0):
    """Maximal covered set when no step may cover a protected example."""
    current = 0
    while True:
        initial = current
        for r in rules:
            if not r.good & protect and r.eligible(current):
                current |= r.good
        if current==initial:
            return current


def bits(v):
    while v:
        w = v & -v
        yield w
        v ^= w


def greedy(rules, objective, group_size=4):
    """Break ties by public rule order. Prefer total coverage after the first key."""
    assert objective in ("linked","single")
    coverage=0
    order=[]
    total=closure(rules)
    width=(total.bit_length()+group_size-1)//group_size
    groups=[((1<<group_size)-1)<<(group_size*j) for j in range(width)]
    while coverage!=total:
        eligible=[j for j,r in enumerate(rules) if r.eligible(coverage)]
        assert eligible
        def value(j):
            v=rules[j].good | coverage
            complete=sum((g & v)==g for g in groups) if objective=="linked" else 0
            return complete,v.bit_count()
        best=max(eligible,key=value)
        coverage |= rules[best].good
        order.append(best)
    assert len(order)==len(set(order))
    return tuple(order)


class Family:
    """No held-out evidence is pooled. The cache key is a rule firing pattern."""

    def __init__(self,rules):
        self.rules=tuple(rules)
        self.total=closure(self.rules)
        self.attainable=lru_cache(maxsize=8192)(self._attainable)

    def _attainable(self,fire):
        """Which actions can be first for some maximal consistent training list?

        Any prefix must abstain here. For a firing rule to be first, some
        correct training example must remain uncovered at that step. Try a
        witness by prohibiting all prefix steps that cover this example.
        """
        quiet=[r for j,r in enumerate(self.rules) if not ((fire>>j)&1)]
        seen=closure(quiet)
        possible=[]
        masks={}
        for j,r in enumerate(self.rules):
            if not (fire>>j)&1 or r.bad & ~seen or not r.good:
                continue
            if r.good & ~seen or not r.bad:
                possible.append(j)
                continue
            for w in bits(r.good):
                if w not in masks:
                    masks[w]=closure(quiet,w)
                if not r.bad & ~masks[w]:
                    possible.append(j)
                    break
        return tuple(possible),seen==self.total

    def results(self,answers):
        assert len(answers)==len(self.rules)
        fire=sum(1<<j for j,y in enumerate(answers) if y is not None)
        indices,skip=self.attainable(fire)
        outcomes={answers[j] for j in indices}
        assert None not in outcomes
        if skip:
            outcomes.add(None)
        assert outcomes
        return outcomes


def brute(rules):
    """All legal maximal orderings. Only for tiny counterexamples."""
    def descend(seen,path):
        choices=[j for j,r in enumerate(rules) if r.eligible(seen)]
        if not choices:
            yield seen,path
        for j in choices:
            yield from descend(seen|rules[j].good,path+(j,))
    return list(descend(0,()))


def check():
    cases=0
    records=0
    def verify(rules, exhaustive=True):
        nonlocal cases,records
        fam=Family(rules)
        seq=brute(rules)
        assert {v for v,_ in seq}=={fam.total}
        records+=1
        for order in (greedy(rules,"linked",2),greedy(rules,"single",2)):
            assert (fam.total,order) in seq
        masks=range(1<<len(rules)) if exhaustive else [rng.getrandbits(len(rules)) for _ in range(4)]
        for mask in masks:
            compare={next((j for j in path if (mask>>j)&1),None) for _,path in seq}
            indices,skip=fam.attainable(mask)
            result=set(indices)
            if skip:
                result.add(None)
            assert result==compare,(rules,mask,result,compare)
            cases+=1
    # Three rules over two cases with arbitrary abstentions and mistakes.
    space=[Rule("a",g,b) for g,b in product(range(4),repeat=2) if not g&b]
    for rs in product(space,repeat=3):
        verify(rs)
    rng=random.Random(227)
    for k in range(2000):
        n=rng.randrange(1,10)
        rules=[]
        for j in range(rng.randrange(1,8)):
            g=rng.getrandbits(n)
            b=rng.getrandbits(n) & ~g
            rules.append(Rule(str(j),g,b))
        verify(rules,False)
    # Matching the error prerequisite is insufficient if that inevitably
    # consumes all of the rule's correct examples as well.
    f=Family([Rule("earlier",3,0),Rule("late",1,2)])
    assert f.attainable(2)==((),True)
    print("Verified",records,"libraries and",cases,"possible firing patterns")


if __name__=="__main__":
    check()
