"""A new clock-free held-out writer pool of elapsed-time comparisons."""
from collections import defaultdict
import os,random,re,sys
from .numwords import duration
from .author2 import Writer,key
from .review import source
from .spacing import readings as spacing


def request(n=800):
    for i in range(n):
        rng=random.Random(key('elapsed',i))
        uid=key('last-elapsed',i)
        choice=i%2
        values=sorted(rng.sample(range(8,98),2))[::1-2*choice]
        adj=('shorter','longer')[choice]
        for side in (0,1):
            a,b=('red','blue')[::1-2*side]
            x,y=values[::1-2*side]
            for rep in (0,1):
                lhs=[f'First inspections, in seconds: {a} {x}, {b} {y}.',
                     f'The initial check of {a} took me {x} seconds whereas {b} took {y} seconds.',
                     f'I made a note of my first looks: {a} lasted {x} seconds, {b} lasted {y} seconds.',
                     f'I clocked {x} seconds with {a} and {y} with {b} on my first round.'][(i//2+rep+side)%4]
                rhs=[f'I gave a second look to the item whose inspection was {adj}.',
                     f'I revisited the one on which I spent the {adj} amount of time.',
                     f'The one I went back to had the {adj} recorded duration.',
                     f'I checked the one with the {adj} duration again.'][(i//8+2*rep+side)%4]
                text=' '.join((lhs,rhs)[::1-2*((i//4+side)%2)])
                yield dict(id=uid,order=side,kind=8,choice=choice,seed=key('elapsed-text',uid,side,rep),source=text,
                    prompt=f"""Please edit my interview answer lightly for natural spoken English. Give only the edited words.
"{text}"
Keep {a} and {b} in that order, once each, and both durations in digits. The repeated look really occurred. Keep the terms "{adj}" and "seconds". No chronological transitions, other events, explanation or decisions.""")


def candidates():
    g=defaultdict(list)
    for d in source('elapsed'):
        s=' '.join(d['text'].split())
        t=duration(d|dict(text=s))
        if not t:continue
        g[d['id']].append(dict(part='elapsed',writer='oss',id=d['seed'],latent=d['id'],choice=d['choice'],
                      phase='test',kind=8,source=d['source'],text=t,first=('red','blue')[d['order']]))
    for v in g.values():
        if len(set(x['first'] for x in v))==2:yield from v


def inspect(style):
    for d in candidates():
        flip=key('elapsed-rev',d['id'],style)%2
        s=d['text']
        if flip:s=re.sub(r'\b(red|blue)\b',lambda m:'red' if m[0].lower()=='blue' else 'blue',s,flags=re.I)
        line=['Which one was inspected twice? Use the values to work it out.',
              'What mark belongs to the thing the speaker actually saw again? Compare both values.'][style]
        yield dict(id=d['id'],reverse=flip,seed=key('elapsed-read',d['id'],style),
                 prompt=f"""{line}
"{s}"
Give one sentence of evidence. On a separate final line write RED or BLUE. Reject a mere plan, unclear wording or inconsistent account by writing REJECT.""")


if __name__=='__main__':
    m=sys.argv[1]
    path={'oss':'gpt-oss-20b-6cee5e81','14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57'}[m]
    engine=Writer(os.environ['R']+'/models/'+path,int(os.environ['CUDA_VISIBLE_DEVICES']))
    if m=='oss':engine.write('elapsed',list(request()),86,.9)
    else:
        variant=int(m=='14')
        engine.write('judge'+m+'-spacing',list(spacing(variant)),94,0)
        engine.write('judge'+m+'-elapsed',list(inspect(variant)),94,0)
