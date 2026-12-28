"""Unambiguous time references, replacing a scope-ambiguous temporal pilot."""
from collections import defaultdict
import random
import re
from .author2 import key
from .review import source
from .audit_more import normal
from .assembly import SENSITIVE,PALETTE


def clocks(author,n=1792):
    for i in range(n):
        rng=random.Random(key('time',author,i))
        h=rng.choice((8,9,10,11) if author=='32' else (1,2,3,4,5))
        low,high=sorted(rng.sample(range(1,60),2))
        choice=i%2
        lhs,rhs=(f'{h}:{low:02}',f'{h}:{high:02}')[::1-2*choice]
        which=('earlier','later')[choice]
        target=(f"I revisited only the item with the {which} of those two recorded times."
                if author=='32' else f"The one I looked at again was the one with the {which} timestamp.")
        for side in range(2):
            a,b=('red','blue')[::1-2*side]
            x,y=(lhs,rhs)[::1-2*side]
            info=(f"My log shows my first looks as {a} at {x} and {b} at {y}."
                if author=='32' else f"I recorded {x} for {a} and {y} for {b} on my initial pass.")
            s=' '.join((info,target)[::1-2*side])
            style=rng.choice(('conversational','precise','informal','attentive','reflective','concise','matter-of-fact','slightly hesitant'))
            yield dict(id=key('time-pair',author,i),kind=9,choice=choice,order=side,source=s,seed=key('clock',author,i,side),
                prompt=f"""Write my account in ordinary {style} first-person speech.
"{s}"
Keep {x} and {y} in exactly that order, with their correct labels. Keep both labels once each, {a} then {b}. The word "{which}" must qualify the timestamp in the statement about the repeat visit. Do not reveal the chosen label or make any other claim. Keep the same two facts. Return only the short revised account.""")


def approved(r):
    if r['finish']!='stop':return None
    s=r['text'].strip().strip('“”"').strip()
    if not 13<=len(s.split())<=47 or SENSITIVE.search(s):return None
    if not re.fullmatch(r"[\w .,'’?!:;—\-–]+",s):return None
    t=s.lower()
    if (set(normal(t).split())&PALETTE)-{'red','blue'}:return None
    if re.findall(r'\b(red|blue)\b',t)!=['red','blue'][::1-2*r['order']]:return None
    time=lambda z:re.findall(r'\d+:\d+',z)
    numeric=lambda z:re.findall(r'\d+',z)
    if time(t)!=time(r['source']) or numeric(t)!=numeric(r['source']):return None
    if time(t)[0]>time(t)[1] and re.search(r'\b(?:then|followed|next|afterwards|before|subsequently)\b',t):return None
    relation=('earlier','later')[r['choice']]
    if not re.search(r'\b'+relation+r'\s+(?:of|recorded|stamp|time|entry|log|initial)',t):return None
    if ('later','earlier')[r['choice']] in t:return None
    if re.search(r'\b(?:rule|select\w*|explain\w*|labelled|mention\w*|chosen|colou?r|instead|revised|answer|because)\b',t):return None
    if not re.search(r'\b(?:again|revisit\w*|back|second|return\w*|recheck\w*|another|twice)\b',t):return None
    return s


def eligible_clock(author):
    part='clock'+author
    people=defaultdict(list)
    for r in source(part):
        t=approved(r)
        if t:
            people[r['id']].append(dict(id=r['seed'],latent=r['id'],kind=9,choice=r['choice'],
                first=('red','blue')[r['order']],text=t,source=r['source'],writer=author,part=part))
    for pair in people.values():
        if len(pair)==2:yield from pair


def readings(author,style):
    for r in eligible_clock(author):
        rev=key('clockreview',r['id'],style)%2
        s=r['text']
        if rev:s=re.sub(r'\b(red|blue)\b',lambda m:'red' if m[0].lower()=='blue' else 'blue',s,flags=re.I)
        task=('Identify the mark of the item this person returned to. Match each clock time to an item and compare the times.' if style else
              'Which labelled item did the speaker personally revisit? Look at the exact clock readings before deciding.')
        yield dict(id=r['id'],reverse=rev,seed=key('clockscore',r['id'],style),prompt=f"""{task}
"{s}"
Write a brief explanation and end on a separate line with just RED, BLUE, or REJECT if the story is inconsistent or unclear.""")
