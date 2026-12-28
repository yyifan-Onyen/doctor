"""Registered one-action implementation. Upstream loss and trainer stay unchanged."""
import argparse
import json
import os
import time

import torch
from transformers import AutoTokenizer, set_seed
from .decision_state import DecisionPolicy
from .ppo_control import (BATCH, DEST, K, LETTERS, LR, MODELS, SRC, STEPS, WEIGHTS,
                          digest, evidence, execute, grade, hardware, load, menu, name, once,
                          prompt, public, schedule, validate)


def implementation():
    return {p:digest(p) for p in (
        'drsi/ppo_state.py','drsi/decision_state.py','drsi/ppo_blocks.py',
        'drsi/ppo_callbacks.py','drsi/ppo_control.py','drsi/last_question.py',
        'revisit/policy.py','revisit/record.py','drsi/chat.py')}


def compare(a):
    b=a.size
    p,q=[DEST/name(b,27,a.tag,phase) for phase in ('full','resume')]
    x,y=[json.loads((z/'done.json').read_text()) for z in (p,q)]
    assert x['restored']==0 and y['restored']==2
    assert x['steps']==y['steps']==3 and x['feedback']==y['feedback']==192
    assert x['policy']==y['policy'] and x['initial']==y['initial']
    assert x['optimizer_updates']==y['optimizer_updates']==6
    assert all(x['policy'][t]!=x['initial'][t] for t in ('policy','value'))
    assert digest(p/'draw-002.json')==digest(q/'draw-002.json')
    assert digest(p/'spec.json')==digest(q/'spec.json')
    spec=json.loads((p/'spec.json').read_text())['parameters']
    assert spec['program']==implementation() and spec['micro']==a.micro and spec['forward']==a.forward
    data=load('fit')
    samples=[r for step in range(3) for r in json.loads((p/f'draw-{step:03d}.json').read_text())['samples']]
    for i,yhat,reward,s,z in samples:
        assert z==1 and yhat in LETTERS and reward==grade(data[i],yhat)['hit']
    assert len(samples)==192 and {v[2] for v in samples}=={0,1}
    outcome=dict(size=b,program=implementation(),reward_sum=sum(v[2] for v in samples),n=len(samples),
                 replay_samples=len(samples)//3,match=x['policy'],episode=digest(p/'draw-002.json'),
                 elapsed=[x['seconds'],y['seconds']],peak=x['peak_gib'],micro=a.micro,forward=a.forward,
                 parity=json.loads((p/'equivalence.json').read_text()),spec=digest(p/'spec.json'))
    once(evidence(a.tag,b),outcome)
    print('Preflight passed',b,outcome,flush=True)


@torch.no_grad()
def equivalence(model, texts, actions):
    """Direct dense transformer calls, including the suffix, with no reward lookup."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Model
    results=[]
    for offset in (0,304,672,960):
        indices=[offset+i for i in (0,1,1,3,4,4,4,5)]
        n=max(map(len,(texts[i] for i in indices)))
        t=torch.tensor([[0]*(n-len(texts[i])) +texts[i]+[actions[j%6]]
                        for j,i in enumerate(indices)],device=model.device)
        mask=torch.tensor([[0]*(n-len(texts[i]))+[1]*(len(texts[i])+1) for i in indices],
                          device=t.device,dtype=torch.bool)
        h=Qwen3Model.forward(model.model,input_ids=t,attention_mask=mask,
            position_ids=mask.long().cumsum(1)-mask.long(),use_cache=False,return_dict=True).last_hidden_state[:, -2]
        direct=model.lm_head(h).float()[:,actions]
        packed=model(t,attention_mask=mask).logits[:,-2].float()[:,actions]
        table=model.model(t,mask).last_hidden_state[:,-2]
        from_table=model.lm_head(table).float()[:,actions]
        for x in (packed,from_table):
            d=(direct.softmax(-1)-x.softmax(-1)).abs().max().item()
            results.append([d,(direct-x).abs().max().item(),int((direct.argmax(-1)!=x.argmax(-1)).sum())])
    print('Check of causal logit parity',results,flush=True)
    assert all(r==[0.,0.,0] for r in results)
    return results


def train(a):
    b=a.size
    hardware(b//4+3)
    uid=str(torch.cuda.get_device_properties(0).uuid)
    assert torch.cuda.device_count()==1
    use=a.phase=='formal'
    if use:
        for size in (4,8):
            note=json.loads(evidence(a.tag,size).read_text())
            assert note['program']==implementation()
            if size==b:
                assert note['micro']==a.micro and note['forward']==a.forward
    else:
        assert a.trial==27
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
    opts=dict(size=b,steps=steps,stride=32 if use else 2,lr=LR,trial=a.trial,batch=batch,
              micro=a.micro,forward=a.forward,length=1,driver=digest(__file__),program=implementation())
    set_seed(a.trial)
    actor=DecisionPolicy.from_pretrained(str(MODELS[b]),local_files_only=True,
             dtype='bfloat16',attn_implementation='sdpa').to('cuda')
    t=time.time()
    actor.model.index(tokens,allowed,tokenizer.pad_token_id)
    torch.cuda.synchronize()
    once(logs/f'index-{os.getpid()}.json',dict(seconds=time.time()-t,prompts=len(tokens),time=time.time()))
    if not use:once(logs/'equivalence.json',equivalence(actor,tokens,allowed))
    print('Indexed',len(tokens),'unlabelled prefixes',time.time()-t,flush=True)
    result=execute(src=SRC,output=target,logs=logs,options=opts,indices=indices,tokens=tokens,judge=judge,
         model=actor,tokenizer=tokenizer,previous=previous,allowed=allowed)
    once(logs/f'memo-{os.getpid()}.json',
        dict(lookups=actor.model.lookups,unique_prefix_and_width=len(actor.model.cached)))
    print('Finished',tag,result['seconds'],result['peak_gib'],flush=True)


if __name__=='__main__':
    validate()
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8' and os.environ.get('PYTHONHASHSEED')=='27'
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int,choices=[4,8])
    p.add_argument('phase',choices=['full','resume','compare','formal'])
    p.add_argument('trial',nargs='?',type=int,default=27)
    p.add_argument('--tag',required=True)
    p.add_argument('--micro',type=int,required=True)
    p.add_argument('--forward',type=int,required=True)
    a=p.parse_args()
    if a.phase=='compare':compare(a)
    else:train(a)
