"""Independent indirect tests of reference resolution.

One latent experience is rendered twice, with opposite marker order.
The illustrator only sees the claim, never the key or the final menu.
Every passage must pass two independent, shuffled readings.
"""
import os
import random
import re
import sys
from collections import Counter,defaultdict
from .author2 import key,Writer
from .review import A,source
from .audit_more import normal,clean
from .assembly import votes, SENSITIVE, PALETTE
from .voices import STYLES

D = [
 ("the light was on", "the light was off", "the light was on", "the light was off"),
 ("my friend was beside me", "I was on my own", "I had company", "nobody was with me"),
 ("I had my glasses on", "I had taken off my glasses", "I was wearing glasses", "I had no glasses on"),
 ("I was standing up", "I was sitting down", "I was on my feet", "I was seated"),
 ("my colleague had arrived", "I was still waiting for my colleague to arrive", "my colleague was already there", "my colleague had yet to arrive"),
 ("I had a pen in my hand", "my hands were empty", "I was holding a pen", "I had nothing in my hands"),
 ("it was before lunch", "I had finished lunch", "I had yet to eat lunch", "I had already eaten lunch"),
 ("I was talking", "I was silent", "I was speaking", "I didn't say anything"),
 ("I was wearing a hat", "my head was bare", "I had my hat on", "I had no hat on"),
 ("I had my jacket on", "I had taken off my jacket", "I was wearing a jacket", "I wasn't wearing a jacket"),
 ("I was listening to music", "the music was off", "music was playing", "there was no music"),
 ("I could hear people talking", "the room was silent", "I could hear voices", "it was quiet"),
]
E = [
 ("I drew a box around it", "I underlined it", "boxed", "underlined"),
 ("I circled it", "I crossed it out", "circled", "crossed out"),
 ("I printed its name", "I wrote its name in cursive", "printed", "wrote in cursive"),
 ("I noted it in pencil", "I noted it in ink", "wrote in pencil", "wrote in ink"),
 ("I wrote it on the front of the sheet", "I wrote it on the back of the sheet", "listed on the front", "listed on the back"),
 ("I put it at the top of the page", "I put it at the bottom of the page", "placed at the top", "placed at the bottom"),
 ("I wrote it in the margin", "I wrote it in the middle of the page", "put in the margin", "put in the center"),
 ("I wrote it in a notebook", "I entered it in my phone", "kept on paper", "kept on my phone"),
 ("I recorded a voice memo", "I took a photo", "made a voice note about", "photographed"),
 ("I wrote myself a memo", "I told a friend about it", "put in a memo", "mentioned to my friend"),
 ("I drew a sketch", "I took a photograph", "sketched", "photographed"),
 ("I put its name in capital letters", "I used lower case for its name", "wrote in capitals", "wrote in lower case"),
]


def proposition(author,i):
    rng=random.Random(key('relation',author,i))
    k=i%4
    flag=i//4%2
    indexes=range(6) if author=='14' else range(6,12)
    # Facts and the selected extreme are fixed across the two versions.
    if k==0:
        lo,hi=sorted(rng.sample(range(7 if author=='14' else 10,98),2))
        v=[lo,hi][::1-2*flag]
        facts=[f'My initial look at {mark} lasted {z} seconds.' for mark,z in zip(('red','blue'),v)]
        selector=('shorter','longer')[flag]
        target=f'I went back to the one with the {selector} initial look.'
    elif k==1:
        h=rng.choice([8,9,10,11]) if author=='14' else rng.choice([1,2,3,4,5])
        times=sorted(rng.sample(range(1,59),2))
        t=[f'{h}:{v:02d}' for v in times[::1-2*flag]]
        facts=[f'My first look at {m} was at {s}.' for m,s in zip(('red','blue'),t)]
        selector=('earlier','later')[flag]
        target=f'I went back to the one I had first looked at {selector} that day.'
    else:
        relation=rng.choice((D if k==2 else E)[slice(min(indexes),max(indexes)+1)])
        v=relation[:2][::1-2*flag]
        selector=relation[2+flag]
        if k==2:
            facts=[f'When I first looked at {m}, {s}.' for m,s in zip(('red','blue'),v)]
            target=f'I went back to the one I first saw when {selector}.'
        else:
            facts=[f'On my first pass, for {m}, {s}.' for m,s in zip(('red','blue'),v)]
            target=f'I went back to the one I {selector}.'
    return k,flag,facts,target


def requests(author,pairs=3072,repeats=2):
    for i in range(pairs):
        kind,flag,facts,target=proposition(author,i)
        for rep in range(repeats):
            for side in (0,1):
                u,v=('red','blue')[::1-2*side]
                sentences=facts[::1-2*side]
                initial=(i//8+rep+side)%2
                s=' '.join(([target]+sentences) if initial else (sentences+[target]))
                register=STYLES[(i//4+side+rep*5)%len(STYLES)]
                prompt=f"""Please put my account into ordinary spoken English. Here are the facts:
{s}
Make a {register} statement in the first person. Mention {u} then {v}, once each. Keep any numbers exactly as digits and preserve the same two associations. Keep the rule for which one I looked at again. Do not explicitly state the colour selected by that rule. Do not name the objects or say why I looked. Output only my statement in 20 to 48 words."""
                yield dict(id=key('group',author,i),kind=8+kind,choice=flag,order=side,rep=rep,source=s,
                    seed=key('indirect',author,i,side,rep),prompt=prompt)


def normalize(r):
    t=r['text'].strip().strip('“”"').strip()
    if not 13<=len(t.split())<=60 or not re.fullmatch(r"[\w .,'’?!:;—\-–]+",t):return None
    if r['finish']!='stop' or SENSITIVE.search(t):return None
    order=[x.lower() for x in re.findall(r'\b(red|blue)\b',t,re.I)]
    if order!=['red','blue'][::1-2*r['order']]:return None
    if (set(normal(t).split())&PALETTE)-{'red','blue'}:return None
    if not re.search(r'\b(?:I|my|me)\b',t,re.I):return None
    if re.search(r'\b(?:reason|interview|rewrite|speaker|narrator|account|answer|colour|color|statement)\b',t,re.I):return None
    if not re.search(r'\b(?:again|re-?visit\w*|back|second|return\w*|recheck\w*|another|twice)\b',t,re.I):return None
    if r['kind']<=9:
        numbers=lambda z:re.findall(r'\b\d+(?::\d+)?\b',z)
        if numbers(t)!=numbers(r['source']):return None
    return t


def eligible(author):
    part='indirect'+author
    pool=defaultdict(list)
    for r in source(part):
        t=normalize(r)
        if t:pool[r['id']].append(dict(id=r['seed'],latent=r['id'],kind=r['kind'],choice=r['choice'],
            first=('red','blue')[r['order']],text=t,source=r['source'],writer=author,part=part))
    for group in pool.values():
        if len({r['first'] for r in group})==2: yield from group


def inspect(author,style):
    for r in eligible(author):
        rev=key('indirect_read',style,r['id'])%2
        t=r['text']
        if rev:t=re.sub(r'\b(red|blue)\b',lambda m:'blue' if m[0].lower()=='red' else 'red',t,flags=re.I)
        line=('Read this recollection carefully. Resolve its indirect description of the second visit. Which of the two did I personally revisit?',
              'An interviewee looked at two things once each and went back to one for a second look. Infer which one that was from the verbal evidence. Be precise about comparisons.')[style]
        prompt=f"""{line}
"{t}"
Give a one-sentence explanation and then on the last line only the colour RED or BLUE. If unclear, implausible, or inconsistent, write REJECT instead."""
        yield dict(id=r['id'],reverse=rev,seed=key('judge-i',style,r['id']),prompt=prompt)


def run(model,actions):
    models={'14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57','oss':'gpt-oss-20b-6cee5e81'}
    engine=Writer(os.environ['R']+'/models/'+models[model],int(os.environ['CUDA_VISIBLE_DEVICES']))
    for cmd in actions:
        if cmd=='write':
            engine.write('indirect'+model,list(requests(model)),102,.85)
        elif cmd.startswith('original'):
            from .corroborate import run as previous
            _,part,style=cmd.split(':')
            previous(engine,model,part,int(style))
        else:
            author,style=cmd.split(':')
            engine.write('judge'+model+'-indirect'+author,list(inspect(author,int(style))),94,0)


if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
