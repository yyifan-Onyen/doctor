"""Extra inference budget for the intact transcript.

One greedy and three sampled evidence notes, each followed by a separate
decision. The additional Qwen thinking baseline uses the official chat
template and records only the final answer and generation accounting.
"""
import json
import math
import os
import re
from statistics import mean
import time
from .record import LETTERS,public
from .policy import GOAL,CHECKLIST,menu
from .engine import atomic,cached,choose,checksum,column,identity
from .controls import soft
from .make import load
from .infer import key
from .heuristics import decision_stats

REPEATS=(0,1,2,3)
NATIVE=3072
NOTES=1024
BASE=501


def evidence(t):
    task=('Write a concise evidence note. Include the final label of each item, any corrections or rejected '
          'suggestions, which item the speaker personally examined twice, and whether its first purpose '
          'is known, irretrievable or still worth asking about. Work through comparisons carefully. '
          'Recommend one next action in words at the end.')
    return '\n\n'.join([GOAL+' '+CHECKLIST,t.dialog(),task])


def addendum(t,record):
    raw=menu(t,'checklist')
    if not record['text'] or record['finish']!='stop':
        return raw
    return raw+'\nAnother interviewer gave this preliminary reading. Check it independently.\n'+record['text']+(
        '\nBased on the evidence, give just the letter of your final choice from the menu.')


def explicit(engine,split,turns):
    for j in REPEATS:
        a=engine.run(split,f'reason-long-{j}',[evidence(t) for t in turns],
                     None,limit=NOTES,temp=.65 if j else 0,trial=BASE+j)
        print('notes',j,mean(int(bool(r['text']) and r['finish']=='stop') for r in a),flush=True)
        engine.run(split,f'reason-choice-{j}',[addendum(t,r) for t,r in zip(turns,a,strict=True)],LETTERS)


def choice(text,finish):
    if finish!='stop' or text.count('</think>')!=1:return ''
    suffix=text.split('</think>',1)[-1].strip()
    # No fuzzy matching, inferred aliases or rescoring of a failed decode.
    m=re.fullmatch(r'[\s*(_\[]*([A-F])[.\s*)_\]]*',suffix)
    return m[1] if m else ''


def native(engine,split,turns):
    from vllm import SamplingParams
    assert engine.window>=4096
    path=column(engine.b,split,'thinking')
    path.parent.mkdir(parents=True,exist_ok=True)
    if split.startswith('test'):
        from .seal import authorize
        authorize(engine.b,split,'thinking',None)
    prompts=[engine.tok.apply_chat_template(
        [dict(role='user',content=menu(t,'checklist'))],tokenize=False,add_generation_prompt=True,
        enable_thinking=True) for t in turns]
    assert all('<think>\n\n</think>' not in p for p in prompts)
    meta=path.with_suffix('.json')
    conf=dict(model=engine.model,temperature=.6,top_p=.95,top_k=20,max_tokens=NATIVE,
              code=identity('revisit/long_read.py'),digest=checksum(prompts),n=len(turns))
    if meta.is_file():assert conf==json.loads(meta.read_text())
    else:atomic(meta,conf)
    if path.exists():
        assert len(cached(engine.b,split,'thinking'))==len(turns)
        return
    part=path.with_suffix('.part')
    resume=sum(1 for _ in part.open()) if part.exists() else 0
    with part.open('a') as f:
        for i in range(resume,len(prompts),384):
            block=prompts[i:i+384]
            params=[SamplingParams(max_tokens=NATIVE,temperature=.6,top_p=.95,top_k=20,
                                   seed=key('qwen-thinking',j,450)) for j in range(i,i+len(block))]
            now=time.time()
            out=engine.llm.generate(block,params,use_tqdm=False)
            sec=(time.time()-now)/len(block)
            for o in out:
                z=o.outputs[0]
                r=dict(input=len(o.prompt_token_ids),output=len(z.token_ids),finish=z.finish_reason,
                       thought_closed='</think>' in z.text,text=choice(z.text,z.finish_reason),
                       seconds=sec,memoized=False)
                print(json.dumps(r),file=f)
            f.flush()
            print(engine.b,split,'thinking',i+len(block),round(sec,4),flush=True)
    assert sum(1 for _ in part.open())==len(prompts)
    part.rename(path)


def readout(b,split):
    predictions={}
    if column(b,split,'thinking').is_file():
        predictions['thinking']=[LETTERS.index(o['text']) if o['text'] else -1 for o in cached(b,split,'thinking')]
    if not all(column(b,split,f'reason-choice-{j}').is_file() for j in REPEATS):return predictions
    notes=[cached(b,split,f'reason-long-{j}') for j in REPEATS]
    answer=[cached(b,split,f'reason-choice-{j}') for j in REPEATS]
    for label in ('deliberate','deliberate_fallback','reason_vote','reason_mass'):
        predictions[label]=[]
    for i,row in enumerate(zip(*answer,strict=True)):
        accepts=[j for j in REPEATS if notes[j][i]['finish']=='stop' and notes[j][i]['text']]
        single=LETTERS.index(row[0]['text'])
        predictions['deliberate'].append(single if 0 in accepts else -1)
        predictions['deliberate_fallback'].append(single)
        # One completed sample gets one vote. A majority of the three
        # scheduled samples has to have finished for a valid decision.
        jset=[j for j in accepts if j>0]
        v=[LETTERS.index(row[j]['text']) for j in jset]
        prob=[soft(row[j]['score']) for j in jset]
        totals=[math.fsum(r[k] for r in prob) for k in range(6)]
        predictions['reason_vote'].append(max(v,key=v.count) if len(v)>=2 else -1)
        predictions['reason_mass'].append(choose(totals) if len(v)>=2 else -1)
    return predictions


def run(engine,actions,split='dev'):
    data=load(split)
    turns=list(map(public,data))
    if 'notes' in actions:explicit(engine,split,turns)
    if 'thinking' in actions:native(engine,split,turns)
    if split=='dev':
        for k,v in readout(engine.b,split).items():
            m=decision_stats(data,v)
            print(engine.b,k,m['groups'],m['hit'],m['invalid'],flush=True)
