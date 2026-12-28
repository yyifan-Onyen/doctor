"""One official PPOTrainer call for the single-question comparison."""
import argparse
import json
import os
from pathlib import Path
import time

from drsi.ppo_callbacks import digest, once
from .ppo_blocks import execute
from drsi.last_question import STEPS, K, BATCH, schedule
from drsi.scope import validate
from revisit.author2 import hardware
from revisit.engine import MODELS, WEIGHTS, RUN, RAID, prompt
from revisit.make import load
from revisit.policy import menu
from revisit.record import LETTERS, grade, public

SRC=RAID/'downloads'/'rev27'/'ppo-v1.9.0'
DEST=RUN/'adaptation'
LR=3e-5


def name(b,trial,tag,phase):
    assert tag.isalnum() and trial in (27,37,47)
    return f'ppo-{b}-{trial}'+('' if phase=='formal' else f'-check{tag}-{phase}')


def evidence(tag,b):
    return RUN/'ppo-check'/f'{tag}-{b}.json'


def compare(tag,b):
    a,c=[DEST/name(b,27,tag,phase) for phase in ('full','resume')]
    x,y=[json.loads((p/'done.json').read_text()) for p in (a,c)]
    assert x['restored']==0 and y['restored']==2
    assert x['steps']==y['steps']==3
    assert x['policy']==y['policy'] and x['initial']==y['initial']
    assert x['optimizer_updates']==y['optimizer_updates']==6
    assert all(x['policy'][t]!=x['initial'][t] for t in ('policy','value'))
    assert digest(a/'draw-002.json')==digest(c/'draw-002.json')
    assert digest(a/'spec.json')==digest(c/'spec.json')
    data=load('fit')
    samples=[r for step in range(3) for r in json.loads((a/f'draw-{step:03d}.json').read_text())['samples']]
    for i,yhat,reward,s,z in samples:
        assert z==1 and yhat in LETTERS and reward==grade(data[i],yhat)['hit']
    assert {v[2] for v in samples}=={0,1}
    outcome=dict(size=b,blocks=digest('drsi/ppo_blocks.py'),launch=digest('drsi/ppo_replay.py'),reward_sum=sum(v[2] for v in samples),n=len(samples),
                 replay_samples=len(samples)//3,match=x['policy'],episode=digest(a/'draw-002.json'),
                 elapsed=[x['seconds'],y['seconds']],peak=x['peak_gib'],file=digest(__file__),
                 callbacks=digest('drsi/ppo_callbacks.py'),spec=digest(a/'spec.json'))
    once(evidence(tag,b),outcome)
    print('Preflight passed',b,outcome,flush=True)


def train(a):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,set_seed
    b=a.size
    hardware(b//4+3)
    uid=str(torch.cuda.get_device_properties(0).uuid)
    assert torch.cuda.device_count()==1
    use=a.phase=='formal'
    if use:
        for size in (4,8):
            note=json.loads(evidence(a.tag,size).read_text())
            assert note['file']==digest(__file__) and note['callbacks']==digest('drsi/ppo_callbacks.py')
            assert note['blocks']==digest('drsi/ppo_blocks.py') and note['launch']==digest('drsi/ppo_replay.py')
    else:
        assert a.trial==27
        # The short preflight can coexist with an ongoing SFT process.
        # Refuse to start if a memory-intensive operation has replaced it.
        free,total=torch.cuda.mem_get_info()
        assert free>total*.64,(free,total)
        torch.cuda.set_per_process_memory_fraction(.56)
    rows=load('fit')
    tag=name(b,a.trial,a.tag,a.phase)
    logs=DEST/tag
    target=WEIGHTS/tag
    if (logs/'done.json').is_file():
        print('Already complete',tag);return
    logs.mkdir(parents=True,exist_ok=True)
    once(logs/f'launch-{os.getpid()}.json',dict(gpu=os.environ['CUDA_VISIBLE_DEVICES'],uuid=uid,
         pid=os.getpid(),time=time.time(),phase=a.phase,trial=a.trial))
    steps=STEPS if use else 3
    batch=BATCH if use else 64
    span=batch//K
    order=schedule(a.trial,len(rows),steps)
    indices=[x for j in range(steps) for x in order[j*32:j*32+span] for _ in range(K)]
    tokenizer=AutoTokenizer.from_pretrained(str(MODELS[b]),local_files_only=True,padding_side='left')
    tokens=[tokenizer.encode(prompt(menu(public(row),'base')),add_special_tokens=False) for row in rows]
    actions=[tokenizer.encode(c,add_special_tokens=False) for c in LETTERS]
    assert all(len(x)==1 for x in actions)
    allowed=[x[0] for x in actions]
    def judge(i,generated):
        assert len(generated)==1 and generated[0] in allowed
        y=LETTERS[allowed.index(generated[0])]
        return grade(rows[i],y)['hit'],y
    previous=None
    if a.phase=='resume':
        previous=WEIGHTS/name(b,27,a.tag,'full')/'checkpoint-2'
    elif use:
        prior=[f.parent for f in target.glob('checkpoint-*/seal.json')]
        if prior:previous=max(prior,key=lambda p:int(p.name.split('-')[-1]))
    micro=a.micro or (8 if b==4 else 4)
    opts=dict(size=b,steps=steps,stride=32 if use else 2,lr=LR,trial=a.trial,batch=batch,
              micro=micro,forward=a.forward or micro*2,length=1,driver=digest(__file__),
              program={p:digest(p) for p in ('revisit/policy.py','revisit/record.py','drsi/last_question.py','drsi/chat.py')})
    set_seed(a.trial)
    actor=AutoModelForCausalLM.from_pretrained(str(MODELS[b]),local_files_only=True,
             dtype='bfloat16',attn_implementation='sdpa')
    result=execute(src=SRC,output=target,logs=logs,options=opts,indices=indices,tokens=tokens,judge=judge,
         model=actor,tokenizer=tokenizer,previous=previous,allowed=allowed)
    print('Finished',tag,result['seconds'],result['peak_gib'],flush=True)


if __name__=='__main__':
    validate()
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=[4,8])
    p.add_argument('phase',choices=['full','resume','compare','formal'])
    p.add_argument('trial',nargs='?',type=int,default=27)
    p.add_argument('--tag',default='c')
    p.add_argument('--micro',type=int)
    p.add_argument('--forward',type=int)
    a=p.parse_args()
    if a.phase=='compare':compare(a.tag,a.size)
    else:train(a)
