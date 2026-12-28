"""Dedicated duration and timestamp phrasings for each evaluation stage."""
from collections import defaultdict
import os
import random
import re
import sys
from .author2 import Writer,key
from .assembly import normal,SENSITIVE,PALETTE
from .review import source
from .clocks import approved
from .voices import STYLES


def statements(who):
    phases=[('screen',256),('confirm',576),('dev',256)] if who=='14' else [('test',768)]
    for phase,count in phases:
        for kind in ((8,9) if who=='14' else (8,)):
            for i in range(count):
                uid=key('quantity',who,phase,kind,i)
                rng=random.Random(uid)
                choice=i%2
                if kind==9:
                    h={'screen':6,'confirm':7,'dev':12}[phase]
                    low,high=sorted(rng.sample(range(60),2))
                    lhs,rhs=(f'{h}:{low:02}',f'{h}:{high:02}')[::1-2*choice]
                    direction=('earlier','later')[choice]
                    rule=f'Say "{direction} timestamp" about the entry I revisited. Keep each exact clock reading.'
                else:
                    lhs,rhs=sorted(rng.sample(range(7,99),2))[::1-2*choice]
                    direction=('shorter','longer')[choice]
                    rule=f'Keep the word "{direction}" for the comparison. Keep the durations in seconds as digits.'
                for side in (0,1):
                    a,b=('red','blue')[::1-2*side]
                    x,y=(lhs,rhs)[::1-2*side]
                    if kind==9:
                        facts={
                            'screen':(f'I put down {x} by {a} and {y} by {b} for my first visits.',
                                      f'My second look was at the entry bearing the {direction} timestamp.'),
                            'confirm':(f'The time of my first check was {x} for {a}, versus {y} for {b}.',
                                    f'I went back to whichever one carried the {direction} timestamp.'),
                            'dev':(f'In my notes, {a} has {x} and {b} has {y} next to it from when I first checked them.',
                                   f'I checked the one with the {direction} timestamp again.'),
                        }[phase]
                    else:
                        facts={
                            'screen':(f'I timed my first checks of {a} and {b} at {x} and {y} seconds respectively.',
                                      f'My second visit was to the one with the {direction} duration.'),
                            'confirm':(f'My stopwatch read {x} seconds for my first look at {a} and {y} seconds for my first look at {b}.',
                                    f'I went back to the item with the {direction} reading on the stopwatch.'),
                            'dev':(f'Timing the first round, I got {x} seconds on {a} versus {y} seconds on {b}.',
                                   f'It was the {direction} of those two looks that I repeated.'),
                            'test':(f'Checking {a} took me {x} seconds the first time, compared to {y} seconds for {b}.',
                                    f'I took another look at the one with the {direction} initial viewing time.'),
                        }[phase]
                    s=' '.join(facts[::1-2*((side+i//2)%2)])
                    yield dict(id=uid,kind=kind,phase=phase,choice=choice,order=side,source=s,seed=key('say',uid,side),
                          prompt=f"""Put the following information into {rng.choice(STYLES)} first person conversational English.
"{s}"
Keep the exact associations and the same comparison. Use the words {a} then {b} and the numbers {x} then {y}, each once. {rule} Do not explicitly name the object seen twice. State only the two measurements and the decision to look again. Output just the brief account.""")


def duration(r):
    s=r['text'].strip().strip('“”"').strip()
    if not 15<=len(s.split())<=49 or r['finish']!='stop' or SENSITIVE.search(s):return
    if not re.fullmatch(r"[\w .,'’?!:;—\-–]+",s):return
    t=s.lower()
    if (set(normal(t).split())&PALETTE)-{'red','blue'}:return
    if re.findall(r'\b(red|blue)\b',t)!=['red','blue'][::1-2*r['order']]:return
    if re.findall(r'\d+',t)!=re.findall(r'\d+',r['source']):return
    if re.findall(r'\b(?:shorter|longer)\b',t)!=[('shorter','longer')[r['choice']]]:return
    if 'seconds' not in t:return
    if not re.search(r'\b(?:again|revisit\w*|back|second (?:visit|look|check)|return\w*|recheck\w*|another|twice|repeat\w*)\b',t):return
    if re.search(r'\b(?:rule|forced|confus\w*|regret\w*|upset|had to|decid\w* to|want\w* to|will|would|plan\w*|became|nervous|then)\b',t):return
    return s


def collect(who):
    part='number'+who
    by=defaultdict(list)
    for r in source(part):
        t=(duration if r['kind']==8 else approved)(r)
        if not t:continue
        by[r['id']].append(dict(part=part,writer=who,id=r['seed'],latent=r['id'],choice=r['choice'],phase=r['phase'],
                                kind=r['kind'],source=r['source'],text=t,first=('red','blue')[r['order']]))
    for v in by.values():
        if len(v)==2:yield from v


def readings(who,style):
    for d in collect(who):
        rev=key('measure',style,d['id'])%2
        s=d['text']
        if rev:s=re.sub(r'\b(red|blue)\b',lambda m:'red' if m[0].lower()=='blue' else 'blue',s,flags=re.I)
        pre=('Identify both values, then resolve which one the speaker personally looked at twice.',
             'Which item got the repeat visit? Compute the comparison from the numbers.')[style]
        yield dict(id=d['id'],reverse=rev,seed=key('evidence',d['id'],style),prompt=f"""{pre}
"{s}"
Give a short justification. On a separate final line write RED or BLUE. If ambiguous, inconsistent, or a plan without a completed visit, write REJECT instead.""")


if __name__=='__main__':
    m,who=sys.argv[1:]
    path={'14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57','oss':'gpt-oss-20b-6cee5e81'}[m]
    engine=Writer(os.environ['R']+'/models/'+path,int(os.environ['CUDA_VISIBLE_DEVICES']))
    if m==who:engine.write('number'+who,list(statements(who)),95,.88)
    else:engine.write('judge'+m+'-number'+who,list(readings(who,int(m!='32'))),100,0)
