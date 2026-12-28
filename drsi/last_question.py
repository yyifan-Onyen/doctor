"""Doctor experiment entry for budgeted single-action SFT and official GRPO.

Data preparation and the rollout callback control only the sampling and the
binary reward. The trainer and loss are from the project's pinned upstream
packages. Every input is an independent one-turn observation.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

from drsi import chat
from revisit.author2 import hardware
from revisit.engine import MODELS,RUN,WEIGHTS,atomic,cached,checksum,identity,prompt,weights
from revisit.infer import key
from revisit.policy import menu
from revisit.make import load
from revisit.record import LETTERS,grade,public

K=8
BATCH=256
STEPS=128
DATA=RUN/'adaptation'
LORA_MODULES=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']


def schedule(seed,n,steps=STEPS):
    perm=random.Random(key('doctor-menu',seed))
    stream=[]
    while len(stream)<steps*(BATCH//K):
        stream.extend(perm.sample(range(n),n))
    return stream[:steps*(BATCH//K)]


def sample_pool(rows,columns,seed,steps):
    order=schedule(seed,len(rows),steps)
    result=[]
    for idx,i in enumerate(order):
        scores=columns[i]['score']
        assert len(scores)==6
        mass=[math.exp(s-max(scores)) for s in scores]
        for k in range(K):
            answer=random.Random(key('sft-draw',seed,idx,k)).choices(LETTERS,weights=mass)[0]
            result.append((i,answer,grade(rows[i],answer)['hit']))
    return result


def completed(name):
    return (DATA/name/'done.json').exists()


def save_spec(name,d):
    file=DATA/name/'spec.json'
    if file.exists():assert checksum(json.loads(file.read_text()))==checksum(d)
    else:atomic(file,d)


def prepare_sft(a,rows,params):
    from transformers import AutoTokenizer
    from datasets import Dataset,DatasetDict
    name=a.name
    storage=DATA/name
    weights_file=WEIGHTS/name
    path=storage/'tokens'
    budget=sample_pool(rows,cached(a.b,'fit','base'),a.seed,a.steps)
    assert len(budget)==BATCH*a.steps
    correct={i:y for i,y,ok in budget if ok}
    assert all(grade(rows[i],y)['hit'] for i,y in correct.items())
    save_spec(name,params|dict(draws=len(budget),passed=sum(x[2] for x in budget),
                              unique=len(correct),pool_hash=checksum(budget)))
    if path.exists():
        print('using encoded dataset',path)
        return
    weights_file.mkdir(parents=True,exist_ok=True)
    atomic(storage/'pool.json',budget)
    tok=AutoTokenizer.from_pretrained(str(MODELS[a.b]))
    records={}
    for i,y in correct.items():
        p=menu(public(rows[i]),'base')
        chat.check(tok,[dict(role='user',content=p)])
        x=tok.encode(prompt(p),add_special_tokens=False)
        label=tok.encode(y,add_special_tokens=False)
        assert len(label)==1 and len(x)+1<=768
        records[i]=dict(input_ids=x+label,labels=[-100]*len(x)+label,attention_mask=[1]*(len(x)+1))
    assert records
    rng=random.Random(a.seed)
    order=[]
    # Equal prompt weighting among examples supported by at least one
    # correct draw. Reuse demonstrations without counting any new feedback.
    while len(order)<len(budget):order+=rng.sample(sorted(records),len(records))
    train=[records[i] for i in order[:len(budget)]]
    tmp=storage/'encode'
    DatasetDict(train=Dataset.from_list(train)).save_to_disk(str(tmp))
    tmp.rename(path)
    atomic(storage/'counts.json',dict(input=sum(len(r['input_ids'])-1 for r in train),output=len(train)))


def reward(completions,success,**kwargs):
    return success


def rollout(rows,order,seed,folder):
    from vllm import SamplingParams
    def generate(prompts,trainer):
        t0=time.time()
        step=trainer.state.global_step
        n=BATCH//K
        idx=order[step*n:(step+1)*n]
        source=[i for i in idx for _ in range(K)]
        assert list(prompts)==list(map(str,source))
        tok=trainer.processing_class
        choices=[tok.encode(c,add_special_tokens=False) for c in LETTERS]
        assert all(len(x)==1 for x in choices)
        allowed=[x[0] for x in choices]
        inputs=[tok.encode(prompt(menu(public(rows[i]),'base')),add_special_tokens=False) for i in idx]
        assert max(map(len,inputs))<768
        context=[tokens for tokens in inputs for _ in range(K)]
        requests=[dict(prompt_token_ids=x) for x in context]
        samples=[SamplingParams(max_tokens=1,temperature=1.,top_p=1.,
                     allowed_token_ids=allowed,seed=key('grpo',seed,step,j),logprobs=0)
                     for j in range(BATCH)]
        out=trainer.vllm_generation.llm.generate(requests,samples,use_tqdm=False)
        actions=[];good=[];logprobs=[];log=[]
        for i,ans in zip(source,out,strict=True):
            seq=ans.outputs[0]
            ids=list(seq.token_ids)
            assert len(ids)==1 and ids[0] in allowed
            letter=LETTERS[allowed.index(ids[0])]
            value=grade(rows[i],letter)['hit']
            actions.append(ids)
            good.append(float(value))
            logprobs.append([seq.logprobs[0][ids[0]].logprob])
            log.append([i,letter,value,len(ans.prompt_token_ids),len(ids)])
        atomic(folder/f'draw-{step:03d}.json',dict(samples=log,seconds=time.time()-t0))
        return dict(prompt_ids=context,completion_ids=actions,logprobs=logprobs,success=good)
    return generate


def grpo(a,rows,params):
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer,set_seed
    from trl import GRPOConfig,GRPOTrainer
    t0=time.time()
    save=WEIGHTS/a.name
    logs=DATA/a.name
    order=schedule(a.seed,len(rows),a.steps)
    save_spec(a.name,params|dict(order=order))
    tok=AutoTokenizer.from_pretrained(str(MODELS[a.b]))
    set_seed(a.seed)
    assert BATCH%a.micro==0
    accum=BATCH//a.micro
    config=GRPOConfig(
        output_dir=str(save),per_device_train_batch_size=a.micro,gradient_accumulation_steps=accum,
        steps_per_generation=accum,num_generations=K,max_steps=a.steps,learning_rate=a.lr,
        lr_scheduler_type='constant_with_warmup',warmup_steps=min(5,a.steps-1),weight_decay=0.,
        optim='adamw_torch_fused',max_grad_norm=1.,beta=0.,epsilon=.2,loss_type='dapo',
        scale_rewards='group',temperature=1.,top_p=1.,max_completion_length=1,
        vllm_importance_sampling_correction=False,shuffle_dataset=False,
        seed=a.seed,data_seed=a.seed,bf16=True,gradient_checkpointing=a.gc,
        model_init_kwargs={'dtype':'bfloat16','attn_implementation':'sdpa'},
        use_vllm=True,vllm_mode='colocate',vllm_gpu_memory_utilization=.24 if a.b==4 else .31,
        vllm_max_model_length=768,vllm_enable_sleep_mode=False,logging_steps=1,
        report_to='none',save_strategy='steps',save_steps=min(32,a.steps),disable_tqdm=True,
        dataloader_num_workers=0,remove_unused_columns=False)
    trainer=GRPOTrainer(model=str(MODELS[a.b]),args=config,reward_funcs=reward,
        processing_class=tok,train_dataset=Dataset.from_dict({'prompt':list(map(str,order))}),
        peft_config=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=LORA_MODULES,
                               task_type='CAUSAL_LM'),
        rollout_func=rollout(rows,order,a.seed,logs))
    ready=time.time()
    resume=bool(list(save.glob('checkpoint-*/trainer_state.json')))
    trainer.train(resume_from_checkpoint=resume or None)
    assert trainer.state.global_step==a.steps
    assert any(v.get('grad_norm',0)>0 for v in trainer.state.log_history)
    p=save/f'checkpoint-{a.steps}'
    if not (p/'adapter_model.safetensors').exists():trainer.save_model(str(p))
    end=time.time()
    atomic(logs/'done.json',dict(steps=a.steps,feedback=a.steps*BATCH,history=trainer.state.log_history,
            weights=weights(p),adapter=str(p),resumed=resume,start=t0,ready=ready,end=end,
            seconds=end-ready,total_seconds=end-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30))


def finalize_sft(a):
    p=WEIGHTS/a.name
    state=json.loads((p/'trainer_state.json').read_text())
    assert state['global_step']==a.steps
    assert any(h.get('grad_norm',0)>0 for h in state['log_history'])
    stats=json.loads((p/'train_results.json').read_text())
    atomic(DATA/a.name/'done.json',dict(steps=a.steps,feedback=a.steps*BATCH,adapter=str(p),
           weights=weights(p),history=state['log_history'],seconds=stats['train_runtime'],end=time.time()))


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['sft','sftdone','grpo'])
    p.add_argument('b',type=int,choices=[4,8])
    p.add_argument('seed',type=int)
    p.add_argument('--steps',type=int,default=128)
    p.add_argument('--micro',type=int)
    p.add_argument('--lr',type=float,default=3.e-5)
    p.add_argument('--tag',default='')
    p.add_argument('--gc',action='store_true')
    a=p.parse_args()
    a.name=f'{a.action.removesuffix("done")}-{a.b}-{a.seed}'+('-'+a.tag if a.tag else '')
    assert all(c.isalnum() or c=='-' for c in a.name)
    assert 0<a.steps<=128 and a.b in (4,8) and os.environ['DRSI_QWEN']==str(MODELS[a.b])
    assert (RUN/'entry.json').is_file(), 'Need shortcut clearance'
    if completed(a.name):
        print('already complete',a.name)
        return
    if a.action=='sftdone':
        finalize_sft(a)
        return
    hardware({4:4,8:5}[a.b])
    if a.micro is None:a.micro=8 if a.b==4 else 4
    rows=load('fit')
    files=['drsi/last_question.py','drsi/last_question.sh','drsi/chat.py','revisit/record.py','revisit/policy.py']
    params=dict(args=vars(a),data=checksum(rows),code={s:identity(s) for s in files})
    atomic(DATA/a.name/'launch.json',dict(pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],started=time.time()))
    if a.action=='sft':prepare_sft(a,rows,params)
    else:grpo(a,rows,params)


if __name__=='__main__':cli()
