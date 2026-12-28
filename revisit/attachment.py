"""Attach an event, or a reference to an event, to one of two masked mentions.

Only the anonymized account reaches the linguistic checks. They do not see a
key, a name, a correctly labeled example, another interview or any outcome.
A returned position is an opinion. It can be wrong and it can be withheld.
"""
import re
from functools import lru_cache

from . import contrast_terms as ct
from . import experts as ex

BREAK = re.compile(r"[.;?!\n—]+|\b(?:although|whereas|but|yet)\b")
RETURN = ex.BACK + r"|(?:another|additional|extra|one more|second) (?:quick )?(?:look|glance|visit|pass|check)|back to"
TRIVIAL = frozenset("""the a an of for on to while in my her his its this that it he she they our we i with and
at is has not then than as was when were by saw wanted would where time one item go again back around later
went me at looked look after next came took over second checked check out read used had also so just""".split())
LABELS = ("property", "same-word", "same-stem", "paired-attribute", "intention",
          "actor", "frequency", "retraction", "assertion", "return", "negation")


def wordset(segment, normalize):
    terms = [t for t in re.findall("[a-z]+", segment) if t not in TRIVIAL and len(t)>1]
    if normalize:
        terms = [ex.STEMS.get(t, t) for t in terms]
        terms = [re.sub("(?:ing|ly|ed|s)$", "", t) if len(t)>4 else t for t in terms]
    return set(terms)


def contrast(scores):
    a,b = scores
    return None if a==b else int(a<b)


def aligned(text):
    """Two masked object mentions and a third, detached description.

    Intersections with both mentions cancel. A descriptive word in a
    detached sentence votes for the closer mention within the other text.
    """
    clauses = [s for s in BREAK.split(text) if s.strip()]
    questions = [s for s in clauses if "#" not in s and ex.has(RETURN,s)]
    if len(questions)!=1:
        return (None,)*3
    sentence = " . ".join(s for s in clauses if "#" in s)
    assert sentence.count("#")==2
    target = questions[0]
    pos, loc = ct.coordinates(sentence)
    pieces = [[],[]]
    for w in ct.WORD.finditer(sentence):
        if w[0]=="#":
            continue
        x,y = (abs(l-pos[w.start()]) for l in loc)
        if min(x,y)<=16 and x!=y:
            pieces[int(x>y)].append(w[0])
    lines = [" ".join(segment) for segment in pieces]
    votes=[]
    for stem in (False,True):
        table = wordset(target,stem)
        votes.append(contrast([len(table & wordset(q,stem)) for q in lines]))
    linked=[]
    for _,a,b in ct.FAMILIES:
        query = ex.unique(ex.has(a,target),ex.has(b,target))
        if query is None:
            continue
        attributes=[ex.unique(ex.has(a,s),ex.has(b,s)) for s in lines]
        if set(attributes)=={0,1}:
            linked.append(attributes.index(query))
    return *votes,ct.only(linked)


def modifier(text, expr, *, negative):
    """Link an event modifier to its nearest affected mention in the same clause."""
    opinions = []
    offset = 0
    for clause in BREAK.split(text):
        count=clause.count("#")
        if count:
            positions, loc = ct.coordinates(clause) if count==2 else (None,None)
            for m in ex.expression(expr).finditer(clause):
                if count==1:
                    j=offset
                else:
                    center = (positions[m.start()]+positions[m.end()-1])/2
                    costs = [abs(z-center) for z in loc]
                    if costs[0]==costs[1] or min(costs)>14:
                        continue
                    j=int(costs[0]>costs[1])
                opinions.append(j ^ int(negative))
        offset+=count
    assert offset==2
    return ct.only(opinions)


@lru_cache(maxsize=30000)
def cues(text):
    """Output indexed by mention order. Conflict within a cue means abstention."""
    assert text.count("#")==2
    repeated = ct.cues(text)[0]
    exact,stem,attached = aligned(text)
    unreal = modifier(text,ex.MENTAL,negative=True)
    colleague = modifier(text,ex.OTHER,negative=True)
    count = ct.only([modifier(text,ex.TWICE,negative=False),modifier(text,ex.ONCE,negative=True)])
    retract = modifier(text,ex.ERROR+"|"+ex.DROP,negative=True)
    actual = modifier(text,ex.ASSERTED,negative=False)
    returned = modifier(text,RETURN,negative=False)
    deny = modifier(text,ex.DENY,negative=True)
    cues = (repeated,exact,stem,attached,unreal,colleague,count,retract,actual,returned,deny)
    assert len(cues)==len(LABELS) and set(cues)<={0,1,None}
    return cues


def opinions(record):
    masked = ct.anonymize(record)
    labels = cues(masked)
    indices = record.marker_order("account")
    return tuple(indices[j] if j is not None else None for j in labels)


def tests():
    synthetic = [
        ("I marked # with a triangle and # with a circle. I revisited the one with the circle.",1,1),
        ("I revisited the triangle. I marked # with a triangle and # with a circle.",1,0),
        ("I visited # and #. I went back to the ticket.",1,None),
        ("I marked # with a dot and # with a dot. I went back to the dot.",1,None),
        ("I wanted to look at # again. Instead I returned to #.",4,1),
        ("I imagined #. Later, I pictured #.",4,None),
        ("I went back to #. My friend returned to #.",5,0),
        ("I checked # once and # twice.",6,1),
        ("I saw # twice and # once.",6,0),
        ("I was wrong about #. I returned to #.",7,1),
    ]
    for text,k,wanted in synthetic:
        result=cues(text.lower())
        assert result[k]==wanted,(text,k,wanted,result)
    print("checked",len(synthetic),"synthetic statements and conflicts")


if __name__=="__main__":
    tests()
