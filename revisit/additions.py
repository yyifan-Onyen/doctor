"""Additional independent rewrites after pre-policy inventory checks."""
from collections import defaultdict,Counter
import os,random,re,sys
from .numwords import duration,approved
from .review import source
from .author2 import Writer,key


def statements():
    for phase,kind,n in [('screen',8,384),('dev',8,384),('dev',9,256)]:
        for i in range(n):
            skey=key('additions',phase,kind,i)
            mark=i%2
            numbers=sorted(random.Random(skey).sample(range(6,57) if kind==9 else range(7,99),2))[::1-2*mark]
            for side in (0,1):
                a,b=('red','blue')[::1-2*side]
                x,y=numbers[::1-2*side]
                if kind==8:
                    relation=('shorter','longer')[mark]
                    if phase=='screen':
                        first=f'My initial viewing times in seconds were {x} for {a} and {y} for {b}.'
                        second=f'I had another look at the one with the {relation} time.'
                    else:
                        first=f'I spent {x} seconds on {a} compared with {y} seconds on {b} the first time around.'
                        second=f'I revisited whichever got the {relation} look.'
                else:
                    relation=('earlier','later')[mark]
                    first=f'For my first two checks the notebook says {a}, 12:{x:02}, and {b}, 12:{y:02}.'
                    second=f'The one I looked at twice has the {relation} timestamp.'
                s=' '.join((first,second)[::1-2*((i//2+side)%2)])
                mood=['clear','matter-of-fact','casual','brief','natural','precise'][(skey+side)%6]
                yield dict(id=skey,kind=kind,choice=mark,order=side,phase=phase,source=s,seed=key('plus',skey,side),
                    prompt=f"""Reword as short {mood} first-person speech without adding or changing any facts:
"{s}"
Keep the word "{relation}" and each number in digits with the same unit. Use each of {a} and {b} exactly once in that order. Retain the description of the actual second look. Do not specify the order of events or the chosen label. No "then", "before" or "after". Write only my account.""")


def candidates():
    g=defaultdict(list)
    for r in source('additions'):
        t=(duration if r['kind']==8 else approved)(r)
        if t:g[r['id']].append(dict(part='additions',writer='32',id=r['seed'],latent=r['id'],choice=r['choice'],
                    phase=r['phase'],kind=r['kind'],source=r['source'],text=t,first=('red','blue')[r['order']]))
    for rows in g.values():
        if len(rows)==2:yield from rows


def readings(style):
    for d in candidates():
        rev=key('extras',style,d['id'])%2
        t=d['text']
        if rev:t=re.sub(r'\b(red|blue)\b',lambda m:'red' if m[0].lower()=='blue' else 'blue',t,flags=re.I)
        goal=['Which item got a second look? Compare the quantities carefully.',
              'Identify the two measurements and match them to the statement about the return visit. Which object got two looks?'][style]
        yield dict(id=d['id'],reverse=rev,seed=key('plusreview',style,d['id']),prompt=f"""{goal}
"{t}"
Give a short reason. End on a separate line with RED, BLUE or REJECT. Reject unclear, contradictory or implausible accounts.""")


if __name__=='__main__':
    m=sys.argv[1]
    path={'14':'Qwen3-14B-40c06982','32':'Qwen3-32B-9216db57','oss':'gpt-oss-20b-6cee5e81'}[m]
    engine=Writer(os.environ['R']+'/models/'+path,int(os.environ['CUDA_VISIBLE_DEVICES']))
    if m=='32':engine.write('additions',list(statements()),90,.85)
    else:engine.write('judge'+m+'-additions',list(readings(int(m=='14'))),100,0)
