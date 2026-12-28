"""Second interview design. Neither word counts nor item order reveal the return.

Each statement contains two passages. One fixes references, the other relates
the speaker's experience. A world flip exchanges *only* the two references in
one passage. A paraphrase changes both renderings. Every prompt is standalone.
"""
import hashlib,json,os,random,re
from collections import Counter
from pathlib import Path
from .infer import OUT,key
from .audit_more import normal,clean
from .review import A,source,event
from .curate import norm

def flip(s,a,b):
    return re.sub(r'\b('+re.escape(a)+'|'+re.escape(b)+r')\b',lambda m:b if m[0].lower()==a else a,s,flags=re.I)
def tint(s,a,b):
    return re.sub(r'\b(red|blue)\b',lambda m:a if m[0].lower()=='red' else b,s,flags=re.I)
def article(s):
    return ('an ' if s[0] in 'aeiou' else 'a ')+s
TRAIN='blue pink white yellow red green cyan purple'.split()
DEV='red yellow silver brown green blue'.split()
TEST='gold violet brown grey navy coral black silver'.split()
def legend(style,level,x,y,u,v,variant):
    # This key always resolves x to u, y to v. A correction is about the key.
    if level==0:
        return [
            (f"I had put a {u} dot on {x} and a {v} dot on {y}.",f"The {v} mark was on {y}, the {u} one on {x}."),
            (f"To help keep track I flagged {x} in {u}, and {y} in {v}.",f"I used two flags, {v} for {y} and {u} for {x}."),
            (f"By {u} I mean {x}, and by {v} I mean {y}.",f"When I say {v} I'm talking about {y}. When I say {u} it's {x}.")][style][variant]
    if level==1:
        return [
            (f"I said {x} was marked {v} and {y} was marked {u}. I got those marks backwards. Each belongs on the other item.",
             f"My first key put {u} on {y} and {v} on {x}. Swap those two colours to get the correct key."),
            (f"In my first account I linked {x} with {v} and {y} with {u}. That key was the reverse of the actual one.",
             f"I assigned {u} to {y} and {v} to {x} when I told you. Sorry, the labels need to trade places."),
            (f"I've just noticed an error in my key. It reads {x} in {v} and {y} in {u}. Please interchange the two marks.",
             f"One correction to the legend, where I wrote {u} beside {y} and {v} beside {x}. The colours belong the other way around.")][style][variant]
    if level==2:
        return [
            (f"I numbered {x} first and {y} second. I marked the second one {v} and the first {u}.",
             f"The earlier item on my list has the {u} mark, the later one the {v} mark. I listed {y} after {x}."),
            (f"I drew {x} on the left and {y} on the right. The right sketch is {v}, the left one {u}.",
             f"On the page {u} is on the left, {v} on the right. I placed {y} to the right of {x}."),
            (f"I put a star by {x} and a ring by {y}. The ring is {v} and the star is {u}.",
             f"The {u} symbol is a star, the {v} symbol a ring. I gave {y} the ring and {x} the star.")][style][variant]
    if level==3:
        return [
            (f"I wrote {x} beside {u} and {y} beside {v}. Someone suggested exchanging the colours but I kept my original key.",
             f"The {v} label denotes {y} and the {u} one denotes {x}. A proposed swap never happened."),
            (f"My key puts {x} under {u} and {y} under {v}. My colleague's labels are reversed. I'm using mine.",
             f"For me {v} means {y} and {u} means {x}. Ignore the other person's opposite assignments."),
            (f"The record pairs {x} with {u} and {y} with {v}. I nearly said that was inverted, but the record is correct as written.",
             f"Despite my worry about mixing up the marks I got them right. I wrote {v} next to {y} and {u} next to {x}.")][style][variant]
    raise ValueError(level)
def suffix(mode,item,purpose,style,variant):
    # Plans are not memory losses. Unmentioned and obtainable is left implicit.
    if mode==0:return ''
    if mode==1:
        return [
            (f"I can't remember my original reason for looking at {item}, even if asked.",f"Nothing will bring back why I first looked at {item}."),
            (f"Why I checked {item} originally is lost to me for good.",f"I have no memory of my initial reason for checking {item}."),
            (f"My initial purpose in looking at {item} is something I can no longer recall.",f"I won't be able to tell you what prompted my first look at {item}.")][style][variant]
    return [
        (f"I first looked at {item} to {purpose}.",f"The reason for my very first look at {item} was to {purpose}."),
        (f"At the outset I checked {item} to {purpose}.",f"I originally wanted to {purpose} when I looked at {item}."),
        (f"My initial purpose with {item} was to {purpose}.",f"As for {item}, wanting to {purpose} prompted the first look.")][style][variant]
def four(source,voices,index,split,rep=0):
    c,x,p,y,q=source['fields']
    style={'dev':1,'test':2,'shift':2}.get(split,0)
    rng=random.Random(key('d2',source['id'],rep))
    if rng.getrandbits(1):x,p,y,q=y,q,x,p
    names=[x,y]
    why=[p,q]
    colors=[z for z in (TRAIN,DEV,TEST)[style] if z not in normal(' '.join(source['fields'])).split()]
    a,b=rng.sample(colors,2)
    level=(index+rep)%4
    status=(index//4+rep)%4
    statuses=[(0,0),(0,1),(0,2),(1,2)][status][::rng.choice([-1,1])]
    order=rng.randrange(2)
    mention=rng.randrange(2)
    preferred=rng.randrange(2)
    intervene=rng.randrange(2)
    prompt=[f"I was at {c}. I looked at {x} and {y}. I marked each item in my notes. I'd like to work out the original reason for looking at the one I went back to.",
            f"I remember {c}. I checked {x} and {y}. I drew a sketch to keep track. Can we go over my first reason for looking at the one I checked twice?",
            f"This is about {c}. I looked at both {x} and {y}. I gave them marks on paper. For the one I revisited I'd like us to discuss what prompted the first look."][style]
    menu=[f"Ask what prompted the first look at {m}." for m in names]+[f"Close: {m} was revisited. Original purpose not recalled." for m in names]+[f"Close: {m} was revisited. First look was to {r}." for m,r in zip(names,why)]
    ids=rng.sample(range(6),6)
    for h in [0,1]:
        # Red in the canonical statement denotes the personal repeat.
        tags=[a,b][::1-2*(preferred^(h if intervene==0 else 0))]
        z,w=names[mention],names[1-mention]
        u,v=tags[mention],tags[1-mention]
        for var in [0,1]:
            pairs=legend(style,level,z,w,u,v,var)
            narrative=tint(voices[var]['text'],tags[h],tags[1-h])
            if not narrative.endswith(('.', '!', '?')): narrative+='.'
            segments=['Key. '+pairs,'Account. '+narrative]
            evidence='\n'.join(segments[::1-2*var])
            endings=[suffix(statuses[j],names[j],why[j],style,var) for j in (order,1-order)]
            reasons=' '.join(x for x in endings if x)
            answer=evidence+('\nFirst looks. '+reasons if reasons else '')
            answer=re.sub(r'\ba orange\b','an orange',answer)
            yield dict(source=source['id'],world=h,variant=var,items=names,purposes=why,opening=prompt,response=answer,options=[menu[j] for j in ids],
                ids=ids,truth=h+2*statuses[h],level=level,status=status,kind=voices[0]['kind'],passage=intervene,voice=voices[var]['id'])
def check(data):
    assert len(data)%4==0
    for start in range(0,len(data),4):
        a,b,c,d=data[start:start+4]
        assert a['truth']==b['truth']!=c['truth']==d['truth']
        assert len({(r['source'],r['opening'],tuple(r['options'])) for r in (a,b,c,d)})==1
        assert len({r['response'] for r in (a,b,c,d)})==4
        for r,t in ((a,c),(b,d)):
            assert Counter(normal(r['response']).split())==Counter(normal(t['response']).split()),(r['response'],t['response'])
            # Prevent the world flip from changing object order.
            for name in r['items']:
                assert r['response'].lower().count(name.lower())==t['response'].lower().count(name.lower())
            assert r['truth']%2==r['world']
