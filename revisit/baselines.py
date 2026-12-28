"""Frozen prompt optimizers for one-question interviews.

The external GEPA and ACE implementations are the repository's pinned
upstream packages. All model calls stay on the current device. One-token
policies are scored on the same public menu as the other learned policies.
The optimizer may retain a larger private transcript than fits at inference.
"""
from collections import Counter
from math import exp
from pathlib import Path
import json
import random
import time
from types import SimpleNamespace
from .engine import RUN,atomic,checksum,identity,prompt
from .infer import key
from .policy import menu,GOAL
from .make import load
from .record import public,grade,LETTERS
from .search import SEEDS,LIMIT

ROOT=RUN/'baseline'
OPTIMIZERS=('gepa','ace','experience')
INIT={'gepa':GOAL,'ace':'','experience':''}


def prompts(turns,algo,note):
    assert algo in OPTIMIZERS
    if algo=='gepa':
        return [menu(t).replace(GOAL,note,1) for t in turns]
    return [menu(t,'base',note) for t in turns]


def fmt(z):
    if isinstance(z,str):return z
    return '\n'.join(v['content'] for v in z)


class Trial:
    def __init__(self,engine,algo,seed):
        self.engine=engine
        self.b=engine.b
        self.algo=algo
        self.seed=seed
        self.where=ROOT/str(self.b)/f'{algo}-{seed}'
        self.where.mkdir(parents=True,exist_ok=True)
        self.tag=f'opt-{algo}-{seed}'
        self.ledger=[]
        self.feedback=0
        self.rng=random.Random(key('notes',seed))
        self.rows={s:load(s) for s in ['fit','screen']}
        self.turns={s:list(map(public,x)) for s,x in self.rows.items()}
        self.size={s:len(x) for s,x in self.rows.items()}

    def count(self,text):
        return len(self.engine.tok.encode(text,add_special_tokens=False))

    def safe(self,text):
        return self.count(text)<=1050 and all(v not in text for v in ['<think>','</think>','<|im_start|>','<|im_end|>'])

    def infer(self,texts,role,alphabet,cap,temp,charge=0):
        if not texts:return []
        j=len(self.ledger)
        tag=f'{j:04d}-{role}'
        self.feedback+=charge
        assert self.feedback<=LIMIT
        bound=self.engine.window if not alphabet else 2048
        # Crop only optimizer context, never the task prompts or replies.
        maxlen=bound-cap-40
        ids=self.engine.tok(texts,add_special_tokens=False,return_attention_mask=False)['input_ids']
        clipped=0
        for k,tokens in enumerate(ids):
            if len(tokens)>maxlen:
                assert not alphabet
                clipped+=1
                texts[k]=(self.engine.tok.decode(tokens[:maxlen//2])+'\n[...]\n'+
                          self.engine.tok.decode(tokens[-maxlen//2:]))
        out=self.engine.run(self.tag,tag,texts,alphabet,limit=cap,temp=temp,trial=key(self.algo,self.seed,j))
        assert max(o['input']+o['output'] for o in out)<=bound
        self.ledger.append(dict(role=role,tag=tag,n=len(texts),feedback=charge,
                input=sum(z['input'] for z in out),output=sum(z['output'] for z in out),clipped=clipped,
                incomplete=sum(z['finish']=='length' for z in out),digest=checksum(texts)))
        return out

    def discuss(self,role,texts,cap=240):
        return self.infer(list(texts),role,None,cap,.65)

    def judge(self,part,idx,note,draws=1):
        t=[self.turns[part][j] for j in idx]
        if isinstance(note,str):
            assert self.safe(note)
            x=prompts(t,self.algo,note)
        else:
            assert len(t)==len(note)
            x=[prompts([a],self.algo,n)[0] for a,n in zip(t,note,strict=True)]
        o=self.infer(x,part,LETTERS,1,0,len(t)*draws)
        results=[]
        for i,turn,z in zip(idx,t,o,strict=True):
            if draws==1:choices=[z['text']]
            else:
                mass=[exp(s-max(z['score'])) for s in z['score']]
                choices=self.rng.choices(LETTERS,weights=mass,k=draws)
            row=self.rows[part][i]
            results.append([dict(choice=l,hit=grade(row,l)['hit'],text=turn.options[LETTERS.index(l)]) for l in choices])
        return results

    def score(self,note):
        outcomes=self.judge('screen',list(range(self.size['screen'])),note)
        return sum(d[0]['hit'] for d in outcomes)/len(outcomes)

    def order(self,n):
        order=[]
        rng=random.Random(key('bracket',self.seed))
        while len(order)<n:
            order.extend(rng.sample(range(self.size['fit']),self.size['fit']))
        return order[:n]


class GEPAAdapter:
    """Binary traces with no reference answer or other group members."""
    def __init__(self,b,gepa):
        self.trial=b
        self.g=gepa
        self.propose_new_texts=None
        self.n=0

    def evaluate(self,batch,candidate,capture_traces=False):
        part=batch[0][0]
        assert all(x[0]==part for x in batch)
        idx=[x[1] for x in batch]
        text=candidate['instruction']
        if not text.strip() or not self.trial.safe(text):
            trace=[{'Inputs':'(omitted)','Generated Outputs':'(invalid prompt)',
                    'Feedback':'The instruction must have between 1 and 1050 tokens without chat delimiters.'}]*len(idx)
            return self.g.EvaluationBatch(outputs=['']*len(idx),scores=[0.]*len(idx),
                trajectories=trace if capture_traces else None,num_metric_calls=0)
        out=self.trial.judge(part,idx,text)
        scores=[float(o[0]['hit']) for o in out]
        replies=[o[0]['choice']+'. '+o[0]['text'] for o in out]
        trace=None
        if capture_traces:
            trace=[]
            for i,z,v in zip(idx,replies,scores,strict=True):
                t=self.trial.turns[part][i]
                trace.append({'Inputs':t.dialog()+'\n'+t.menu(),'Generated Outputs':z,
                    'Feedback':'Correct action.' if v else 'Incorrect action.'})
        return self.g.EvaluationBatch(outputs=replies,scores=scores,trajectories=trace)

    def make_reflective_dataset(self,candidate,eval_batch,components_to_update):
        return {name:eval_batch.trajectories for name in components_to_update}

    def reflection(self,p):
        self.n+=1
        return self.trial.discuss('reflection',[fmt(p)],cap=650)[0]['text']


def gepa_run(t):
    from hrsi.baselines.gepa_row import _gepa,FileLogger
    g=_gepa()
    a=GEPAAdapter(t,g)
    train=[('fit',i) for i in range(t.size['fit'])]
    valid=[('screen',i) for i in range(t.size['screen'])]
    # A budget check occurs at an iteration boundary. Reserve enough room
    # for two three-example batches and the full validation call.
    result=g.optimize(seed_candidate={'instruction':GOAL},trainset=train,valset=valid,
         adapter=a,reflection_lm=a.reflection,candidate_selection_strategy='pareto',
         reflection_minibatch_size=3,max_metric_calls=LIMIT-len(valid)-6,
         stop_callbacks=lambda state:a.n>=80 or state.i>=120,
         seed=t.seed,display_progress_bar=False,logger=FileLogger(t.where/'gepa.log'))
    assert result.total_metric_calls==t.feedback
    return dict(note=result.best_candidate['instruction'],index=result.best_idx,
        screen=result.val_aggregate_scores[result.best_idx],calls=a.n,
        candidates=result.candidates,scores=result.val_aggregate_scores)


def experience_step(book,text):
    """Apply indexed add, delete, modify and keep operations atomically."""
    import re
    try:
        z=json.JSONDecoder().raw_decode(text[text.index('['):])[0]
    except (ValueError,TypeError):return book,0
    if not isinstance(z,list):return book,0
    v=book.copy()
    n=0
    for item in z:
        if not isinstance(item,dict):continue
        op=str(item.get('op','')).lower()
        content=' '.join(str(item.get('text','')).split())
        if op in ('add','modify') and (not content or len(content.split())>65):continue
        if op=='add':
            if content not in v:v.append(content);n+=1
            continue
        idx=str(item.get('id',''))
        if not idx.isdigit() or len(idx)>3 or not (1<=int(idx)<=len(book)):continue
        i=int(idx)-1
        if op=='delete':v[i]='';n+=1
        elif op=='modify':v[i]=content;n+=1
    return list(dict.fromkeys(s for s in v if s))[:12],n


def library(book):
    return '\n'.join(f'[{i}] {s}' for i,s in enumerate(book,1))


def experience_run(t,rounds=20):
    # Adaptation of Training-Free GRPO to constrained action sequences.
    # A candidate is only a menu action. Represent its full meaning by the
    # corresponding text. Reuse a summary for identical choices in a group.
    note=''
    book=[]
    hist=[dict(note=note,score=t.score(note))]
    seq=t.order(64*rounds)
    for j in range(rounds):
        batch=seq[64*j:64*j+64]
        out=t.judge('fit',batch,note,8)
        mix=[(i,row) for i,row in zip(batch,out) if 0<sum(d['hit'] for d in row)<8]
        if not mix:
            hist.append(hist[-1]|{'mixed':0,'operations':0})
            continue
        summarizers=[]
        items={}
        for i,row in mix:
            question=t.turns['fit'][i].dialog()
            for d in row:
                if (i,d['choice']) in items:continue
                items[i,d['choice']]=len(summarizers)
                summarizers.append(GOAL+'\n'+question+'\nAttempt: '+d['text']+
                     '\nDescribe the factual assumptions made by this attempt in one sentence. Do not propose a new decision.')
        sums=t.discuss('summarize',summarizers,85)
        tasks=[]
        for i,row in mix:
            reports=[]
            for d in row:
                text=sums[items[i,d['choice']]]['text']
                reports.append(('Success' if d['hit'] else 'Failure')+' | '+d['text']+' | '+text)
            tasks.append(GOAL+'\nCurrent experience:\n'+(note or '(empty)')+
                  '\nInterview:\n'+t.turns['fit'][i].dialog()+'\nAttempts:\n'+'\n'.join(reports)+
                  '\nContrast the successful and unsuccessful attempts. State one reusable lesson in 45 words. Avoid case details and letters.')
        lessons=t.discuss('advantage',tasks,100)
        request=(GOAL+'\nExperience bank:\n'+(note or '(empty)')+
                 '\nCandidate lessons:\n'+'\n'.join(o['text'] for o in lessons)+
                 '\nUpdate the bank using all useful differences. Avoid duplicates and case-specific details. Keep at most twelve rules. '
                 'Output only a JSON array with operations. Use op add with text, delete with id, modify with id and text, or keep with id. '
                 'Each text must be a short instruction of at most 65 words. Use numeric existing IDs.')
        z=t.discuss('update',[request],750)[0]['text']
        changed,k=experience_step(book,z)
        while changed and not t.safe(library(changed)):changed.pop()
        book=changed
        note=library(book)
        hist.append(dict(note=note,mixed=len(mix),operations=k,score=t.score(note),draw_hash=checksum(out)))
    best=max(range(len(hist)),key=lambda k:hist[k]['score'])
    return dict(note=hist[best]['note'],index=best,screen=hist[best]['score'],records=hist)


def run(engine,names):
    from .playbook import ace_run
    impl={'gepa':gepa_run,'ace':ace_run,'experience':experience_run}
    for alg in names or OPTIMIZERS:
        assert alg in impl
        for trial in SEEDS:
            t=Trial(engine,alg,trial)
            f=t.where/'result.json'
            if f.exists():
                result=json.loads(f.read_text())
                assert result['feedback']<=LIMIT
            else:
                start=time.time()
                result=impl[alg](t)
                result.update(ledger=t.ledger,elapsed=time.time()-start,feedback=t.feedback,algo=alg,seed=trial,
                     code={u:identity('revisit/'+u+'.py') for u in ['engine','policy','baselines','playbook']})
                assert result['feedback']<=LIMIT and t.safe(result['note'])
                atomic(f,result)
            print(alg,trial,'chosen',result['index'],result['screen'],result['feedback'],flush=True)
            turns=list(map(public,load('dev')))
            engine.run('dev',f'{alg}-{trial}',prompts(turns,alg,result['note']),LETTERS)
