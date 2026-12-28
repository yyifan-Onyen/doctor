"""An order-antisymmetric matching control for an indirect reference.

No source text is shared across decisions. Only the two clauses and a
third independent reference in the same narrative are needed. If either
the parse or the support is inconclusive, forward the original account.
"""
from functools import lru_cache
import re

from . import swap_clauses as parser

TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?")
# Exclude visit and reporting terms, people keep their descriptive roles.
STOP=frozenset("""
 i me my mine myself you your she he they we us our his her them their himself herself
 it's there's that's it its the a an item one thing this that these those there what
 for of in from with by as to and so later then at if is are am were was be been being
 do did does got get has had have having when but while how where time which whom
 onto into out again first initial earlier original originally firstly second
 back went go return revisit took saw seen see look glance during later before after
 pass another once twice put made only either other also onetime would could
 """.split())
NEGATIVE=frozenset("no not never without yet neither".split())


def root(w):
    # Short transparent rules. A failure can only affect this extra vote.
    if w in ("saw","seen"):
        return "see"
    if w in ("did","does"):
        return "do"
    if w in ("drew","drawn"):
        return "draw"
    if w in ("wrote","written"):
        return "writ"
    if len(w)>4 and w.endswith("ies"):
        return w[:-3]+"y"
    for suffix in ("ing","ed","es","s"):
        p=w.removesuffix(suffix)
        if len(p)>=3 and p!=w:
            if suffix in ("ing","ed") and p[-1]==p[-2] and p[-1] not in "ls":
                p=p[:-1]
            return p
    return w.removesuffix("e") if len(w)>4 else w


BANNED=STOP | frozenset(map(root,STOP))


def terms(phrase,*,signed=True):
    words=TOKEN.findall(phrase.casefold().replace("’","'"))
    context=0
    result={}
    for word in words:
        if signed and (word in NEGATIVE or word.endswith("n't")):
            context=4
            continue
        if word in ("but","then","and"):
            context=0
        w=root(word)
        if word not in BANNED and w not in BANNED and len(w)>1:
            direction=-1 if context>0 else 1
            if result.get(w,direction)!=direction:
                result[w]=0
            else:
                result[w]=direction
        context=max(0,context-1)
    return result


def similarity(records,description,signed=True):
    a,b=[terms(p,signed=signed) for p in records]
    t=terms(description,signed=signed)
    votes=[v*(a.get(k,0)-b.get(k,0)) for k,v in t.items()]
    # A conflict is a reason to consult the learned model.
    return int(any(v>0 for v in votes))-int(any(v<0 for v in votes))


@lru_cache(maxsize=8192)
def vote(decomposition, signed=True):
    if decomposition is None:
        return 0
    match=parser.CLAIM.search(decomposition.mention)
    desc=decomposition.mention[match.end():]
    return similarity(decomposition.evidence,desc,signed=signed)


def check():
    records=("I circled the item","the item was crossed out")
    assert similarity(records,"which I circled")==1
    assert similarity(records,"that I crossed out")==-1
    assert similarity(records,"that I never crossed out")==1
    assert similarity(records,"that I never crossed out",False)==-1
    assert similarity(records,"that I crossed then circled")==0
    assert similarity(records,"that I wrote about")==0
    records=("my colleague arrived","I was waiting")
    assert similarity(records,"where my colleague had yet to arrive")==0
    assert similarity(records,"had not arrived")==-1
    from .swap_state import OPEN,corpus
    from .record import public,read
    from .swap_fit import sign
    for part in OPEN:
        n=0
        for r in corpus(part):
            t=public(r)
            d=parser.form(t)
            if d is None:
                assert vote(d)==0
                continue
            assert sign(t) in (0,1) and len(read(t).legal())==2
            for signed in (True,False):
                q=d.mention[parser.CLAIM.search(d.mention).end():]
                assert vote(d,signed)==-similarity(d.evidence[::-1],q,signed)
                n+=1
        print(part,n)


if __name__=="__main__":
    check()
