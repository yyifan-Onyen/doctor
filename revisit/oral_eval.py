"""A separately sealed readout on author paraphrases after the main evaluation."""
import argparse
from collections import defaultdict
from functools import lru_cache
import itertools
from statistics import mean

from . import margins,oral,plain,policy,seal,transfer
from .engine import RUN,checksum,choose,identity,weights
from .infer import key
from .make import load
from .measure import inference
from .record import Turn,LETTERS,grade,passages
from .search import SEEDS,SIZES
from .strong_rules import comparative,program

ROOT=oral.ROOT/'evaluation'
ADAPTED=('grpo','sft','ppo')
POST=('reader','literal')


def registry():
    return dict(creation=checksum(oral.design()),parts=list(oral.PARTS),fit=list(ADAPTED),
        rules=['base','checklist','target','rules','local','symmetric','numbers','calibrated-paired','calibrated-hidden'],
        post=list(POST),trials=list(SEEDS),sizes=list(SIZES),
        files={p:identity(p) for p in ('revisit/oral_eval.py','drsi/oral_eval.py','revisit/engine.py',
           'revisit/margins.py','revisit/measure.py','revisit/transfer.py','revisit/policy.py')})


def register():
    p=ROOT/'design.json'
    if not p.exists():assert not list(ROOT.glob('*/*/*.json'))
    assert seal.read(oral.ROOT/'authoring.json')==oral.design()
    seal.commit(p,registry())
    print('Paragraph evaluation',checksum(registry()))


def rowset(part):
    forms,ids=oral.cohort(part)
    records=oral.prepared(part)
    assert [z['index'] for z in records]==ids
    turns=[Turn(f.first,z['text'],f.options) for f,z in zip(forms,records,strict=True)]
    return turns,[i for i,z in enumerate(records) if z['valid']]


def names(b):
    return {f'{m}-{t}':f'{m}-{b}-{t}' for m,t in itertools.product(ADAPTED,SEEDS)}


@lru_cache(None)
def config(b):
    return {k:v for k,v in margins.selections(b).items() if k.startswith('calibrated-')}


def assign(turns):
    codes=[]
    for t in turns:
        x=transfer.local(t)
        assert tuple(passages(x.opening,x.response).marks)==('blue','red')
        codes.append(x)
    return codes


def prompts(b,part):
    turns,valid=rowset(part)
    ts=[turns[i] for i in valid]
    menu=[transfer.menu(t) for t in ts]
    yield 'base',menu,LETTERS,None
    yield 'checklist',[p.replace(policy.GOAL,policy.GOAL+' '+policy.CHECKLIST) for p in menu],LETTERS,None
    for label,adapter in names(b).items():yield label,menu,LETTERS,adapter
    yield 'target',[transfer.resolve(t,'target') for t in ts],'AB',None
    for k in (0,1):
        yield f'purpose-{k}',[transfer.resolve(t,k) for t in ts],'ABC',None
    views=set(margins.ANCHOR)|set(itertools.chain.from_iterable(config(b).values()))
    reserved=assign(ts)
    for v in sorted(views):
        yield margins.name(v),[margins.reader(q,v).text for q in reserved],'AB',None


def authorization(b,part):
    assert seal.read(ROOT/'design.json')==registry()
    # Both sides are frozen and the earlier evaluation has its own receipt.
    assert seal.finished(b)
    book=seal.registry(b)
    assert all(tag in book['models'] for tag in names(b).values())
    if part=='test':
        assert (ROOT/'dev'/str(b)/'completed.json').exists()
    return book


def collect(engine,part):
    b=engine.b
    verified=authorization(b,part)
    parent=checksum(verified)
    dest=ROOT/part/str(b)
    receipts={}
    for label,texts,alphabet,action in prompts(b,part):
        model=verified['models'][action] if action else None
        trained=model['adapter'] if model else None
        if trained:assert model['weights']==weights(trained)
        p=dest/(label+'.json')
        index=dict(calibration=parent,registration=checksum(registry()),prompts=checksum(texts),
                   alphabet=alphabet,adapter=model,n=len(texts))
        if not p.exists():
            values={}
            unique=list(dict.fromkeys(texts))
            for k in range(0,len(unique),256):
                block=unique[k:k+256]
                requests=[(s,key('paragraph',b,part,label,k+j)) for j,s in enumerate(block)]
                rows=engine.gen(requests,alphabet,adapter=trained)
                for s,z in zip(block,rows,strict=True):
                    assert z['text'] in alphabet
                    values[s]=z
            records=[values[s] for s in texts]
            seal.commit(p,dict(spec=index,outputs=records))
            print(b,part,label,len(texts),len(unique),flush=True)
        result=seal.read(p)
        assert result['spec']==index and len(result['outputs'])==len(texts)
        receipts[label]=identity(p)
    seal.commit(dest/'completed.json',receipts)


def predictions(b,part):
    authorization(b,part)
    d=ROOT/part/str(b)
    done=seal.read(d/'completed.json')
    inp,mask=rowset(part)
    ts=[inp[j] for j in mask]
    results,output={},{}
    for k,texts,alphabet,_ in prompts(b,part):
        p=d/(k+'.json')
        assert done[k]==identity(p)
        stored=seal.read(p)
        assert stored['spec']['prompts']==checksum(texts)
        results[k]=stored['outputs']
        if alphabet==LETTERS:
            output[k]=[LETTERS.index(v['text']) for v in results[k]]
    status={'reader':[[choose(results[f'purpose-{k}'][i]['score']) for k in (0,1)] for i in range(len(ts))],
            'literal':[transfer.literal(t) for t in ts]}
    targets={'target':[choose(v['score']) for v in results['target']]}
    renamed=assign(ts)
    evidence=[passages(t.opening,t.response) for t in renamed]
    targets['rules']=[program(e) for e in evidence]
    policies={'local':(0,), 'symmetric':margins.ANCHOR,'numbers':margins.ANCHOR, **config(b)}
    views=set(itertools.chain.from_iterable(policies.values()))
    for tag,w in policies.items():
        ys=[]
        for i,(t,e) in enumerate(zip(renamed,evidence,strict=True)):
            pred=comparative(e) if tag.startswith(('calibrated-','numbers')) else None
            if pred is None:
                signs={j:margins.reader(t,j).value(results[margins.name(j)][i]['score']) for j in views}
                pred=int(margins.combined(signs,w)<0)
            ys.append(pred)
        targets[tag]=ys
    for label,ids in targets.items():
        for form in POST:
            output[f'{form}-{label}']=[transfer.choices(t).get(y,s[y]) for t,y,s in
                        zip(ts,ids,status[form],strict=True)]
    full={}
    for k,v in output.items():
        z=[-1]*len(inp)
        for i,y in zip(mask,v,strict=True):z[i]=y
        full[k]=z
    return full


def report(b,part):
    ratings={who:oral.ratings(part,who) for who in oral.CHECKS}
    turns,indices=oral.cohort(part)
    approved=oral.prepared(part)
    clean=set.intersection(*[{j for j,x in enumerate(z['rewrite']) if x=='same'} for z in ratings.values()])
    valid={i for i,z in enumerate(approved) if z['valid']}
    data=load(part)
    groups=range(len(indices)//4)
    labels={'all':list(groups),'formed':[i for i in groups if all(4*i+k in valid for k in range(4))],
            'both':[i for i in groups if all(4*i+k in valid&clean for k in range(4))]}
    matched={}
    tests=predictions(b,part)
    for name,choices in tests.items():
        f=RUN/'analysis'/(part+'-plain')/str(b)/(name+'.json')
        old=seal.read(f)
        previous=[old['decisions'][j] for j in indices]
        record={}
        for variant,acts in [('edited',choices),('literal',previous)]:
            marked=[grade(data[i],a) for i,a in zip(indices,acts,strict=True)]
            table=[]
            for j in groups:
                ab=marked[4*j:4*j+4]
                stats={k:mean(z[k] for z in ab) for k in ('hit','unsupported','invalid')}
                table.append(stats|dict(joint=int(stats['hit']==1),target=int(all(z['target'] for z in ab))))
            record[variant]=table
        matched[name]=record
    by_method=defaultdict(list)
    for name,doc in matched.items():
        base=name.rsplit('-',1)[0] if name.rsplit('-',1)[-1] in {str(t) for t in SEEDS} else name
        by_method[base].append(doc)
    summaries={}
    for cohort,ids in labels.items():
        if not ids:continue
        aggregates={}
        for m,v in by_method.items():
            assert len(v) in (1,len(SEEDS))
            averages={k:{u:mean(e[k][j][u] for j in ids for e in v) for u in v[0][k][0]}
                      for k in ('literal','edited')}
            if len(ids)>1:
                delta=[mean(z['edited'][i]['joint']-z['literal'][i]['joint'] for z in v) for i in ids]
                averages.update(contrast=inference(delta))
            aggregates[m]=averages
        summaries[cohort]=aggregates
        print(part,b,cohort,len(ids),[(m,round(100*aggregates[m]['edited']['joint'],2))
               for m in ('base','grpo','sft','ppo','reader-target','reader-numbers','reader-calibrated-paired')])
    seal.commit(ROOT/'summaries'/part/f'{b}.json',
            dict(source=indices,cohorts=labels,scores=summaries,records=matched,definition=checksum(registry())))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['register','dev','test'])
    cli.add_argument('size',nargs='*',type=int)
    args=cli.parse_args()
    if args.action=='register':register()
    else:
        for b in args.size:report(b,args.action)
