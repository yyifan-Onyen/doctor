"""Abstaining readers of public accounts. The key and item identities are hidden.

All classifiers here are deterministic linguistic rules. Each returns a
vote for the first or second mentioned mark, or None for no opinion.
"""
from functools import lru_cache
import re

from .strong_rules import comparative


NAMES = ("frequency", "once", "second", "actor", "companion", "mental", "intention",
         "correction", "withdrawal", "instead", "fact", "negation", "overlap", "stem", "concept")

MENTAL = (r"thought|imag\w*|dream\w*|pictur\w*|consider\w*|ponder\w*|toy\w*|"
          r"wonder\w*|wish\w*|contemplat\w*|fantasi\w*|daydream\w*|in my head|mind|"
          r"plan\w*|intent\w*|intend\w*|meant|minded|would|might|going to|wanted")
INTENT = r"want\w*|meant|intend\w*|going to|would|almost|about to|intend|plan\w*|could have|should have"
OTHER = r"neighbou?r|another person|friend|partner|companion|colleague|co-?worker|teammate|they|other person|someone else"
ERROR = r"mistak\w*|misremember\w*|wrong|mix\w* up|mix-up|misspoke|retract\w*|misstat\w*|incorrect\w*|error|slip|confus\w*"
ASSERTED = r"actually|in fact|truth|really|for real|indeed|in reality|truly|as it turned out|definitely|certainly|did go"
BACK = (r"return\w*|went back|go back|came back|re-?visit\w*|re-?check\w*|"
        r"double[- ]?check\w*|second (?:look|glance|time|inspection|visit)|(?:check\w*|look\w*|see\w*) again")
ONCE = r"once(?!-over)|single|just one|only one|one time|one glance|one look"
TWICE = r"twice|two times|two looks|a couple of times|double[- ]?check\w*"
DENY = r"never|didn.t|did not|without|not|no second|no other|only thought"
DROP = r"forget|disregard|ignore|strike|scratch|cross\w* out|discard|withdraw\w*|retract\w*|take (?:it|that) back"
BREAK = re.compile(r"[,;.?!:—]|\b(?:but|and|although|yet|while|whereas|though|instead of|rather than)\b")
CLAUSE = re.compile(r"[.;?!—]|\b(?:and|but|whereas|while|though|although|yet|rather than|instead of)\b")


@lru_cache(None)
def expression(pattern):
    return re.compile(r"\b(?:"+pattern+r")\b")


def has(pattern, text):
    return bool(expression(pattern).search(text))


def unique(a,b):
    """A unique property identifies one side."""
    return None if bool(a)==bool(b) else int(bool(b))


def sole(halves, pattern, opposite=False):
    z=unique(*(has(pattern,s) for s in halves))
    return None if z is None else z^int(opposite)



def near(text):
    a,b,c=re.split("#",text)
    left=[BREAK.split(x)[-1] for x in (a,b)]
    right=[BREAK.split(x)[0] for x in (b,c)]
    return left,right,[l+" "+r for l,r in zip(left,right,strict=True)]


def actor(phrases):
    labels=[]
    for s in phrases:
        who=re.findall(r"\b(?:i|myself|me|"+OTHER+r")\b",s)
        labels.append(None if not who else int(who[-1] in ("i","myself","me")))
    if labels.count(0)==1:return 1-labels.index(0)
    return None


STOP=set("""the a an first my i on at that one and to or which with was it had for next then before after both of
its while what as thing item did during each other time around from about saw when again went wanted there back
look glance second by tag came could in for either marked marker initially earlier""".split())
STEMS={"sat":"sit","seated":"sit","stood":"stand","feet":"stand","sitting":"sit",
       "drew":"draw","wrote":"write","written":"write","took":"take","was":"be"}
CONCEPTS=(
    ("company",r"friend|companion|company|neighbou?r|colleague|someone"),
    ("alone",r"myself|on my own|nobody|alone|no one"),
    ("quiet",r"quiet\w*|silence|silent|no sound"),
    ("noise",r"loud\w*|nois\w*|talk\w*|voice\w*|chatter\w*"),
    ("bright",r"bright\w*|on|lit|light\w* on"),
    ("dark",r"dark\w*|off|dim\w*|unlit"),
    ("pencil",r"pencil\w*|graphite"),("pen",r"ink|pen"),
    ("hand",r"held|hold\w*|carri\w*|grip\w*"),
    ("check",r"check mark|tick\w*|checked off|checkmark\w*"),
)


def concepts(s,level):
    s=s.replace("#"," ")
    raw=[w for w in re.findall("[a-z]+",s) if w not in STOP and len(w)>2]
    if level==0:return set(raw)
    def stem(w):
        return re.sub(r"(?:ing|ed|es|s|ly)$","",STEMS.get(w,w))[:5]
    v={stem(w) for w in raw}
    if level==2:
        v|={"+"+name for name,pattern in CONCEPTS if has(pattern,s)}
    return v


def refer(text):
    """Compare a description in a separate return clause with each initial mention."""
    units=CLAUSE.split(text)
    triggered=[z for z in units if "#" not in z and has(BACK,z)]
    if len(triggered)!=1:return [None]*3
    prompt=triggered[0]
    history=[z for z in units if "#" in z]
    if len(history)!=2:
        if len(history)!=1 or history[0].count("#")!=2:return [None]*3
        s,t,u=history[0].split("#")
        split=re.split(r"(?:,|\bthen\b)",t)
        if len(split)==1:return [None]*3
        history=[s+split[0],split[-1]+u]
    answers=[]
    for lev in range(3):
        target=concepts(prompt,lev)
        left,right=[len(target&concepts(segment,lev)) for segment in history]
        answers.append(None if left==right else int(right>left))
    return answers


@lru_cache(maxsize=30000)
def votes(text):
    assert text.count("#")==2
    start,middle,finish=text.split("#")
    before,after,local=near(text)
    p=sole(local,TWICE)
    q=sole(local,ONCE,True)
    r=sole(before,BACK)
    if has(MENTAL+"|"+OTHER+"|"+ERROR,text):
        p=q=None
    if has(MENTAL+"|"+OTHER+"|"+ERROR+"|"+DENY,text):
        r=None
    reported=sole([start,middle],OTHER,True)
    if has(r"alone|on my own|standing|seated|company|next to|with my",text):
        reported=None
    mind=sole([start,middle],MENTAL,True)
    intent=sole(local,INTENT,True)
    correction=1 if has(ERROR+"|"+DROP,middle) else None
    disc=sole(local,ERROR+"|"+DROP,True)
    instead=1 if has(r"i meant|that is|i mean|to be precise|i misspoke|sorry|correction|no wait",middle) else None
    real=sole(before,ASSERTED)
    negate=sole(local,DENY,True)
    result=(p,q,r,actor(before),reported,mind,intent,correction,disc,instead,real,negate,*refer(text))
    assert len(result)==len(NAMES)
    return result


def observe(e):
    parts=e.marker_order("account")
    # Replace both marks by the same anonymous symbol. No checker can
    # distinguish a gold label from another word by color or frequency.
    text=e.account.replace("’","'").lower()
    anon=re.sub(r"\b(?:"+"|".join(map(re.escape,e.marks))+r")\b","#",text)
    if comparative(e) is not None:return (None,)*len(NAMES)
    return tuple(None if x is None else parts[x] for x in votes(anon))
