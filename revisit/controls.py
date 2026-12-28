"""Budget and output-space controls for the two-reader policy."""
from collections import Counter
from dataclasses import replace
from math import exp,fsum
from .record import read,LETTERS
from .policy import menu,GOAL
from .engine import cached,choose


def rotate(turn,by):
    return replace(turn,options=turn.options[by:]+turn.options[:by])


def binary(turn,mode,back):
    e=read(turn)
    options=[turn.options[j] for j in e.legal()] if mode=='legal' else e.items
    first,second=options[::-1] if back else options
    question=('Which decision should you make?' if mode=='legal' else
              'Which item did the speaker personally look at twice?')
    return '\n'.join([GOAL,turn.dialog(),e.neutral(),question,'A. '+first,'B. '+second,'Reply only A or B.'])


def generate(engine,split,turns):
    for j in range(1,6):
        engine.run(split,'rotate-'+str(j),[menu(rotate(t,j)) for t in turns],LETTERS)
    for mode in ('legal','target'):
        for back in (False,True):
            engine.run(split,mode+'-'+str(int(back)),[binary(t,mode,back) for t in turns])


def soft(scores):
    row=[exp(x-max(scores)) for x in scores]
    return [x/fsum(row) for x in row]


def predictions(b,split,turns):
    cols=[cached(b,split,'base' if j==0 else f'rotate-{j}') for j in range(6)]
    output={s:[] for s in ('rotate_vote','rotate_mass','rotate_legal','project')}
    for i,t in enumerate(turns):
        eligible=read(t).legal()
        v=[soft(c[i]['score']) for c in cols]
        acts=[(choose(row)+j)%6 for j,row in enumerate(v)]
        posterior=[fsum(row[(k-j)%6] for j,row in enumerate(v)) for k in range(6)]
        output['rotate_vote'].append(max(acts,key=acts.count))
        output['rotate_mass'].append(choose(posterior))
        output['rotate_legal'].append(max(eligible,key=posterior.__getitem__))
        output['project'].append(max(eligible,key=v[0].__getitem__))
    for mode in ('legal','target'):
        a,bwd=[cached(b,split,f'{mode}-{h}') for h in range(2)]
        output[mode]=[]
        output[mode+'_swap']=[]
        for t,x,y in zip(turns,a,bwd,strict=True):
            allowed=read(t).legal()
            output[mode].append(allowed[choose(x['score'])])
            p0,p1=soft(x['score']),soft(y['score'])
            output[mode+'_swap'].append(allowed[choose([p0[0]+p1[1],p0[1]+p1[0]])])
    return output


def invariance(b,split):
    xs=[cached(b,split,'base' if j==0 else f'rotate-{j}') for j in range(6)]
    def count(row):return len({(j+LETTERS.index(z['text']))%6 for j,z in enumerate(row)})
    return dict(Counter(count(row) for row in zip(*xs,strict=True)))
