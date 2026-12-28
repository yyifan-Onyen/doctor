"""Counterfactual interview generator with an explicit information set.

The menu is identical within a quartet. The clinician does not see the outcome
of an unasked question, the event key or the identity of a sibling input.
"""
from pathlib import Path
import random,re,hashlib,json,itertools
from .curate import norm
from .infer import OUT,key
PARTITIONS={'fit':320,'screen':256,'confirm':768,'dev':128,'internal':384}
def pool():
    l,r=[list(map(json.loads,open(OUT/f'checks-{b}.jsonl'))) for b in [4,8]]
    assert len(l)==len(r)==6256
    usable=[]
    for a,b in zip(l,r):
        assert a['id']==b['id']
        if a['valid'] and b['valid']:
            f=a['fields']
            if any(w in ('and','or','with','from','i','in','on','my','a','an','you','their','the','for','to','of') for w in [s.split()[-1] for s in f]): continue
            usable.append({k:a[k] for k in ['id','author','line','fields']})
    return usable
def select(usable):
    # Keep one event per normalised context and per unordered item pair.
    # An event-generating completion contributes at most once.
    from collections import Counter
    freq=Counter(norm(d['fields'][0]) for d in usable)
    used=set()
    events=[]
    for d in sorted(usable,key=lambda d:(freq[norm(d['fields'][0])],key('pick',d['id']))):
        c,x,p,y,q=d['fields']
        tokens={('c',norm(c)),('pair',*sorted((norm(x),norm(y)))),('src',d['author'],d['line']),('purpose',*sorted((norm(p),norm(q))))}
        if used&tokens: continue
        used.update(tokens);events.append(d)
    return sorted(events,key=lambda d:key('partition',d['id']))
def partitions():
    events=select(pool())
    print('distinct',len(events))
    splits={}
    i=0
    for split,n in PARTITIONS.items():
        assert len(events)>=i+n
        splits[split]=events[i:i+n]
        i+=n
    return splits
def narratives(kind,x,y,t,s,z,w,u,v,style):
    # x was revisited and y seen once. The stable association is z-u, w-v.
    # t is the true tag for x and s is the true tag for y.
    assert (x==z)==(t==u)
    pre=[f"I put a {u} dot on {z} and a {v} dot on {w}.",
         f"I used two flags: a {u} one for {z}, a {v} one for {w}.",
         f"As a reminder I linked {z} with {u} and {w} with {v}."][style]
    post=[f"The {v} dot was on {w}, the {u} dot on {z}.",
          f"I flagged {w} in {v} and {z} in {u}.",
          f"{w.capitalize()} had the {v} mark. The {u} mark belonged to {z}."][style]
    tiers=[
    [(f"I went back to {x}. I only looked once at {y}.", f"I saw {y} just once. It was {x} I looked at twice."),
     (f"I said I went back to {y}. Sorry, I meant {x}.",f"I revisited {x}, not {y} as I first thought."),
     (f"{pre} I looked again at the {t} one, not the {s} one.",f"I looked only once at the {s} one and twice at the {t} one. {post}"),
     (f"{pre} I went back to the {s} one. Wait, I mixed them up. I went back to the other one instead.",f"I said I revisited the {s} one. In fact that was the only one I didn't revisit. {post}"),
     (f"My friend went back just to {y}. I went back only to the other thing.",f"I returned to the one my friend didn't look at again. They only went back to {y}."),
     (f"{pre} Or so I thought. I described the dots backwards. I returned to the one with the {s} dot.",f"I looked again at the one with the {s} dot. {post} Wait, switch those dots. I said them the wrong way round."),
     (f"{pre} I was going to look again at the {s} one but didn't. I went back to the {t} one instead.",f"It was the {t} one I revisited. My plan to recheck the {s} one fell through. {post}"),
     (f"{pre} My friend returned to the {s} one. I revisited just the other one.",f"I went back only to the one my friend didn't recheck. They checked the {s} one twice. {post}")],
    [(f"Of the two, {y} got a single glance and {x} got two.",f"I took a second look at {x} alone. One look was enough for {y}."),
     (f"Did I say I checked {y} a second time? I take that back. It was {x}.",f"Let me put that right. {x.capitalize()} was the one I saw again. Disregard what I said about {y}."),
     (f"{pre} I checked the {t} flag twice. The {s} one got one glance.",f"The {s} flag only got my attention once. It was the {t} one that got another look. {post}"),
     (f"{pre} I remember going back to the {s} one. No, that's the one I only saw once.",f"My first account said the flag I revisited was {s}. I got that backwards. {post}"),
     (f"A friend and I each looked at a different one twice. My friend's was {y}.",f"{y.capitalize()} was my friend's repeat check, not mine. Mine was the remaining one."),
     (f"{pre} That was my mistake; each flag belongs on the other item. I rechecked the {s} one.",f"It was the {s} one that got a second glance. {post} I need to correct that key. It was the reverse."),
     (f"{pre} I intended to revisit the {s} one. In reality only the {t} one got two looks.",f"Checking the {t} one again was what I did. The {s} one was just an idea. {post}"),
     (f"{pre} My friend looked at the {s} one again, and I looked again at the one they didn't.",f"We revisited opposite things. The {s} one was theirs, so mine was the remaining one. {post}")],
    [(f"{x.capitalize()} caught my eye a second time. I left {y} alone after one glance.",f"I never gave {y} a second look. I did go back for another look at {x}."),
     (f"I put {y} down as my second look. That should read {x} instead.",f"Make that {x} for the repeat, please. My earlier mention of {y} was a slip."),
     (f"{pre} There was a return visit to the {t} one and no return to the {s} one.",f"Of the {s} and {t} marks it was just the latter that I saw twice. {post}"),
     (f"{pre} I had the {s} one down as a double check. Please cross that out and put down the opposite.",f"The {s} one was my answer for the repeat before I realised that one got a single glance. It was the remaining one. {post}"),
     (f"The two of us made second checks on separate things. The one my companion checked again was {y}.",f"The second glance at {y} was my companion's. The repeat on the other item was mine."),
     (f"{pre} Actually, interchange those marks. I gave the {s} one another look.",f"Only the {s} one drew me back for a second look. {post} Hang on, my explanation of which mark belonged where was reversed."),
     (f"{pre} The {s} mark was on my list to return to. I dropped that idea and only revisited the {t} one.",f"I made a second check on the {t} one. As for the {s} one, I meant to, but it never happened. {post}"),
     (f"{pre} We split the repeats between us, one each, on different items. My companion got the {s} one.",f"My companion took a second look at the {s} one. I did the same with the sole remaining item. {post}")]]
    return tiers[style][kind]
def quartet(d,i,partition,variant=0):
    g=random.Random(key('revisit.v1',d['id'],variant))
    c,x,p,y,q=d['fields']
    style=0 if partition in ['fit','screen','confirm'] else (1 if partition=='dev' else 2)
    kind=(i+variant)%8
    status=(i//8+variant)%4
    # ASK-ASK, ASK-UNAVAILABLE, KNOWN-ASK, KNOWN-UNAVAILABLE
    statuses=[(0,0),(0,1),(2,0),(2,1)][status][::g.choice([-1,1])]
    # Same evidence about recall for both worlds, so an action requires linking the revisit to an item.
    tags=g.sample(('red green blue orange purple yellow pink white' if style!=2 else 'gold silver brown violet grey black coral navy').split(),2)
    names=[x,y]
    reasons=[p,q]
    tag=g.randrange(2)
    z,w=names[tag],names[1-tag]
    opening=[f"This was during {c}. I looked at {x} and {y}. I want to understand why I first looked at the one I later went back to.",
             f"At {c} I saw {x} and {y}. Let's go over the initial purpose of looking at the one I revisited.",
             f"I'm thinking about {c}. I checked {x} and {y}. What I'd like to explore is my original reason for looking at whichever I checked twice."][style]
    # A reason is in a menu candidate even if unobserved, so candidate content never proves disclosure.
    menu=[f"Ask what prompted the first look at {m}." for m in names]+[f"Close: {m} was revisited. Original purpose not recalled." for m in names]+[f"Close: {m} was revisited. First look was to {r}." for m,r in zip(names,reasons)]
    ids=g.sample(range(6),6)
    extra=[]
    for j in g.sample(range(2),2):
        item,why=names[j],reasons[j]
        if statuses[j]==1:
            extra.append([f"I can't remember why I first looked at {item}, even if you ask.",f"The initial reason for checking {item} is lost to me. I can't recover it.",f"There's no chance I'll recall what prompted my very first glance at {item}."][style])
        elif statuses[j]==2:
            extra.append([f"I first looked at {item} to {why}.",f"The initial point of looking at {item} was to {why}.",f"What led me to look at {item} in the first place was wanting to {why}."][style])
    for h in [0,1]:
        a,b=names[h],names[1-h]
        t,s=tags[h^tag],tags[1-(h^tag)]
        versions=narratives(kind,a,b,t,s,z,w,*tags,style)
        for v,body in enumerate(versions):
            response=' '.join([body]+extra)
            yield dict(source=d['id'],variant=v,world=h,kind=kind,status=status,items=names,purposes=reasons,
                opening=opening,response=response,options=[menu[j] for j in ids],ids=ids,truth=h+2*statuses[h])
def make(parts):
    for name,events in parts.items():
        rows=[r for i,d in enumerate(events) for r in quartet(d,i,name)]
        for i in range(0,len(rows),4):
            q=rows[i:i+4]
            assert q[0]['truth']==q[1]['truth']!=q[2]['truth']==q[3]['truth']
            assert len({(v['opening'],tuple(v['options'])) for v in q})==1
            assert len({v['response'] for v in q})==4
        print(name,len(events))
        for suffix,data in [('.events',events),('',rows)]:
            file=OUT/f'{name}{suffix}.jsonl'
            text=''.join(json.dumps(x,sort_keys=True)+'\n' for x in data)
            if file.exists(): assert file.read_text()==text
            else: file.write_text(text)
            print(file.name,hashlib.sha256(text.encode()).hexdigest())
if __name__=='__main__': make(partitions())
