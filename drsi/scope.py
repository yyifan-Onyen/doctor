"""Local experiment entry for the last-question project.

Run through drsi/scope.sh. A command owns a single inference engine, reuses
deterministic columns, and keeps optimization, validation and test roles distinct.
"""
import argparse
import json
import os
from pathlib import Path
import time
from revisit.engine import Engine,RUN,atomic,identity,cached,checksum,weights
from revisit import fixed,search,policy
from revisit.assembly import RESULTS
from revisit.make import load
from revisit.record import LETTERS,public
from revisit.heuristics import decision_stats
from drsi.last_question import DATA


def validate():
    mark=json.loads((RUN/'entry.json').read_text())
    assert mark['allow_fitting'] and mark['fingerprint']==identity(str(RESULTS/'manifest.json'))
    assert all(value==identity('revisit/'+key+'.py') for key,value in mark['code'].items())


def unmarked_schedule():
    # Both the original source and this replacement digest enter seal.code().
    if identity("drsi/transfer_collect.py") != "4b19bf56ade7508fde44e679a57e7aa7e6a106f67b21495e5512bd5ca628fa52":
        raise RuntimeError("Unmarked evaluation schedule changed")
    from drsi.transfer_collect import schedule
    return schedule()


def pilot_check(engine):
    """Resolution and order effects on the original 32 training scenes."""
    from revisit.pilot import examples,prompt
    rows=list(examples())
    assert len(rows)==32*6*4
    future=[]
    for method in ['direct','blank','checklist']:
        # Rotate the *presentation order* only, keeping every question intact.
        for j in range(6 if method!='blank' else 1):
            current=[r|{k:r[k][j:]+r[k][:j] for k in ['options','ids']} for r in rows]
            answers=engine.run('pilot',method+str(j),[prompt(r,method) for r in current],LETTERS)
            stats=decision_stats(current,[r['text'] for r in answers])
            future.append(dict(shift=j,method=method,**stats))
            print('order',method,j,stats['groups'],stats['hit'],flush=True)
            if method=='blank':assert stats['joint']==0
    atomic(RUN/'pilot'/f'order-{engine.b}.json',future)
    # Strong auxiliary baseline, five independent generate-and-choose draws
    # and a vote. This stays completely separate from formal feedback.
    for draw in range(5):
        prompts=[prompt(r,'reason') for r in rows]
        evidence=engine.run('pilot',f'reason{draw}',prompts,None,limit=200,temp=.7,trial=150+draw)
        augmented=[prompt(r,'checklist')+'\nConsider this tentative reading, which may be wrong.\n'+
                   (o['text'] if o['finish']=='stop' else '[truncated]')+
                   '\nGive your own answer with just the letter.' for r,o in zip(rows,evidence,strict=True)]
        engine.run('pilot',f'vote{draw}',augmented,LETTERS)


def precompute(engine):
    from drsi.last_pilot import free_examples
    free_examples(engine)
    for split in ('fit','dev','screen','confirm'):
        fixed.prepare(engine,split)
    search.save(search.Bank(engine.b))
    search.save(search.Bank(engine.b,'prompt',engine))
    selected(engine,'dev')


def config(b,stem):
    return json.loads((RUN/'search'/str(b)/(stem+'.json')).read_text())['config']


def selected(engine,split):
    from revisit import controls
    b=engine.b
    rows=load(split)
    turns=list(map(public,rows))
    for seed in search.SEEDS:
        chosen=config(b,f'prompt-paired-{seed}')[0]
        note=' '.join(policy.prompt_change(i) for i in chosen)
        for mode,extra in [('base',note),('bm25',str(seed))]:
            label='prompt' if mode=='base' else 'bm25'
            fixed.pre(engine,split,turns,mode,extra,tag=f'{label}-{seed}')
    fixed.post(engine,split,turns)
    controls.generate(engine,split,turns)
    engine.run(split,'open-base',[policy.free(t) for t in turns],None,limit=100)


def evaluate_adapter(engine,split,stem):
    trained=json.loads((DATA/stem/'done.json').read_text())
    adapter=trained['adapter']
    assert trained['weights']==weights(adapter)
    rows=load(split)
    turns=list(map(public,rows))
    z=fixed.pre(engine,split,turns,'base','',path=adapter,tag=stem)
    print(split,stem,decision_stats(rows,[a['text'] for a in z]),flush=True)
    # Common finalizer in the main comparison. Adapted finalizer as a
    # separate sensitivity check with a different probability of closing.
    fixed.post(engine,split,turns,adapter,tag='end-'+stem)
    engine.run(split,'open-'+stem,[policy.free(t) for t in turns],None,adapter=adapter,limit=100)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('size',type=int,choices=[4,8])
    parser.add_argument('action',choices=['pilot','prepare','dev','baselines','probe','sealed'])
    parser.add_argument('names',nargs='*')
    a=parser.parse_args()
    if a.action!='pilot':validate()
    os.environ['VLLM_USE_V2_MODEL_RUNNER']='0'
    # Only the optimizer's internal reflection context needs a longer window.
    window=12288 if a.action=='baselines' else 4096 if 'thinking' in a.names or a.action=='sealed' else 2048
    engine=Engine(a.size,window=window)
    if a.action=='pilot':pilot_check(engine)
    if a.action=='prepare':precompute(engine)
    if a.action=='dev':
        for stem in a.names:evaluate_adapter(engine,'dev',stem)
    if a.action=='baselines':
        from revisit.baselines import run
        run(engine,a.names)
    if a.action=='probe':
        from revisit.probe import run
        with unmarked_schedule():
            run(engine,a.names)
    if a.action=='sealed':
        from revisit.seal import run
        with unmarked_schedule():
            run(engine)


if __name__=='__main__':main()
