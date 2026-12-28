"""Local linguistic cues from a public account after erasing both marks.

Human-designed word families and clause heuristics, informed by the
fitting and development texts. No prompt ID, generator or item is read.
"""
from functools import lru_cache
from itertools import combinations
import re

from . import experts

FAMILIES = (
    ("sitting", r"sit|sitting|sat|seated|in a chair|on a chair|sitting down", r"stand|standing|stood|upright|on my feet"),
    ("light", r"light(?:s)? (?:was |were )?on|bright\w*|lit|on", r"light(?:s)? (?:was |were )?off|dark\w*|dim\w*|unlit|off"),
    ("company", r"alone|on my own|by myself|nobody|without company|no one|solo",
     r"friend|companion|someone|neighbou?r|colleague|company|people"),
    ("sound",r"quiet\w*|silent\w*|silence|without sound|no sound",r"noise|noisy|loud\w*|talking|voices?|sound|chatter\w*"),
    ("hand", r"empty|nothing|bare[- ]handed|free hand",r"held|hold\w*|grasp\w*|carried|gripp\w*"),
    ("medium", r"pencil\w*|graphite",r"ink\w*|pen"),
    ("symbols", r"check(?:ed)?(?: mark| off)|checkmark|tick\w*",r"question(?: mark)?|query|uncertain"),
    ("annotation",r"underline\w*|underlin\w*|line under\w*",r"box\w*|square\w*|rectang\w*"),
    ("recall",r"sketch\w*|drew|draw\w*|illustrat\w*",r"writ\w*|wrote|sentence\w*|in words"),
    ("image",r"sketch\w*|drew|draw\w*|illustrat\w*",r"photo\w*|picture\w*|snapshot\w*|camera"),
    ("type",r"upper[- ]?case|capitals?|caps",r"lower[- ]?case|small letters"),
)
# These trigger competing accounts of a single event, as opposed to
# an anaphor repeating a description from one of two prior events.
CLAIMS = (
    ("count", r"twice|two (?:times|looks|glances|occasions|visits)|second (?:glance|look|visit|time)|double[- ]?check\w*",
     r"once(?!-over)|single(?: time| glance| look)?|one (?:time|glance|look|occasion)|a single"),
    ("speaker", r"i(?: myself)?|myself|personally|for my part", experts.OTHER),
    ("actual", experts.ASSERTED + "|" + experts.BACK, experts.MENTAL),
    ("repair", experts.ASSERTED + "|" + experts.BACK, experts.ERROR + "|" + experts.DROP + r"|earlier mention|i said"),
)
# Compute a simple edit distance on token positions. Crossing a clause
# costs more than crossing a word, even if the word is punctuation-adjacent.
COST = {".": 16, "?": 16, "!": 16, ";": 14, "—": 9, "but": 9, "and": 7, "then": 7, "while": 7,
        "whereas": 8, "although": 8, ",": 2}
WORD = re.compile(r"[\w']+|[^\s]")
NAMES = ("repeat", "count", "speaker", "actual", "repair", "mental", "other", "error", "assert", "twice", "once")


def coordinates(t):
    positions = []
    total = 0
    for m in WORD.finditer(t):
        positions.extend([total]*(m.start()-len(positions)))
        delta = COST.get(m[0], 1)
        positions.extend([total+0.5*delta]*(m.end()-m.start()))
        total += delta
    loc = [positions[m.start()] for m in re.finditer("#", t)]
    assert len(loc) == 2 and loc[0] < loc[1]
    return positions, loc


@lru_cache(None)
def pattern(a,b):
    return re.compile(r"\b(?:(?P<yes>"+a+r")|(?P<no>"+b+r"))\b")


def mentions(t,positions,a,b):
    return [(0.5*(positions[m.start()]+positions[m.end()-1]), int(m["no"] is not None))
            for m in pattern(a,b).finditer(t)]


def only(vals):
    answers = set(vals) - {None}
    return next(iter(answers)) if len(answers)==1 else None


def relation(occ,loc,repeated):
    if len(occ)<2+int(repeated):return None
    # Two opposite attributes align with the two mentions of the
    # markers, in order. Resolve distance ties only by agreement.
    bycost = {}
    for i,j in combinations(range(len(occ)),2):
        (a,u),(b,v) = occ[i],occ[j]
        if u==v:continue
        da,db=abs(a-loc[0]),abs(b-loc[1])
        if max(da,db)>16:continue
        if repeated:
            extra = {s for k,(_,s) in enumerate(occ) if k not in (i,j)}
            if len(extra)!=1:continue
            ans = u ^ next(iter(extra))
        else:
            ans = u
        bycost.setdefault(da+db,[]).append(ans)
    return only(bycost[min(bycost)]) if bycost else None


def attribution(t,pos,loc,expr,opposite):
    spans = [0.5*(pos[m.start()]+pos[m.end()-1]) for m in experts.expression(expr).finditer(t)]
    found = set()
    for c in spans:
        a,b=(abs(z-c) for z in loc)
        if min(a,b)>14 or abs(a-b)<2:continue
        found.add(int(a>b)^int(opposite))
    return only(found)


@lru_cache(10000)
def cues(t):
    positions,loc=coordinates(t)
    description=only(relation(mentions(t,positions,a,b),loc,True) for _,a,b in FAMILIES)
    contrast=[relation(mentions(t,positions,a,b),loc,False) for _,a,b in CLAIMS]
    isolated=[attribution(t,positions,loc,expr,flip) for expr,flip in (
        (experts.MENTAL,True),(experts.OTHER,True),(experts.ERROR+"|"+experts.DROP,True),
        (experts.ASSERTED,False),(experts.TWICE,False),(experts.ONCE,True))]
    ans=(description,*contrast,*isolated)
    assert len(ans)==len(NAMES)
    return ans


def anonymize(e):
    return re.sub(r"\b(?:"+"|".join(map(re.escape,e.marks))+r")\b","#",e.account.replace("’","'").lower())


def observe(e):
    order=e.marker_order("account")
    return tuple(None if v is None else order[v] for v in cues(anonymize(e)))
