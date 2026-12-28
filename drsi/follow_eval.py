"""Immutable ShARC readouts for an observed action and three teacher-forced continuations.

Calls for real prompts precede synthetic alternative replies. Each conditioned
query uses one action candidate as a forced first token (all options
are evaluated, without consulting a reference or a partner).
"""
import argparse
from functools import lru_cache
import os
import time
import numpy as np

from drsi import sharc_eval as original, follow_sft as fit
from revisit import sharc as data, follow_cells as task
from revisit.engine import prompt, checksum, weights, identity
from revisit.seal import attest, read, commit

BATCH=512
MENU=(data.LETTERS,tuple(" "+c for c in task.MORE))


def layout(turns):
    # Insert every actual prompt, then alternatives. Position zero is Yes,
    # position one is No. Empty histories have no second position.
    idx={}
    for x in turns:
        s=task.prompt(x)
        idx.setdefault(s,len(idx))
    actual=len(idx)
    order=[]
    for x in turns:
        if not x.history:
            j=idx[task.prompt(x)]
            order.append((j,j))
            continue
        pair=[]
        for reply in data.LABELS[:2]:
            s=task.prompt(x.branch(reply))
            pair.append(idx.setdefault(s,len(idx)))
        assert pair[x.observed()]<actual and pair[0]!=pair[1]
        order.append(tuple(pair))
    eligible=sorted({j for x,pair in zip(turns,order,strict=True) if x.history for j in pair})
    members=set(eligible)
    assert all((idx[task.prompt(x)] in members)==bool(x.history) for x in turns)
    return tuple(idx),actual,tuple(order),tuple(eligible)


@lru_cache(2)
def inputs(part):
    return layout(data.public(part))


def queries(part):
    texts,actual,order,eligible=inputs(part)
    first=[(i,"") for i in range(len(texts))]
    second=[(i,c) for i in eligible for c in task.MORE]
    for k,values in enumerate((first[:actual],first[actual:],second)):
        for start in range(0,len(values),BATCH):
            yield k,start,values[start:start+BATCH]


def trained(b,arm,t):
    loc,save=fit.paths(b,t,arm)
    outcome=read(loc/"done.json")
    before=read(loc/"begun.json")
    assert before["info"]==fit.run_spec(b,t,arm,10 if b==4 else 5)
    assert outcome["weights"]==weights(save) and outcome["start"]==checksum(before)
    assert outcome["history"]==identity(save/"trainer_state.json")
    assert before["board"] in (4,5,6,7) and len(before["uuid"])>=32
    return save,checksum(outcome)


def folder(b,arm,t,part):
    return task.ROOT/"scores"/part/fit.name(b,t,arm)


def meta(b,arm,t,part):
    from revisit import follow_plan as plan
    stamp=plan.verify() if part=="dev" else plan.gate()
    texts,n,order,eligible=inputs(part)
    path,receipt=trained(b,arm,t)
    return dict(size=b,arm=arm,trial=t,part=part,model=identity(attest(b)),reader=identity(__file__),
                protocol=stamp,training=receipt,adapter=weights(path),prompts=checksum(texts),
                slots=checksum(order),active=checksum(eligible),observed=n,
                total=len(texts)+3*len(eligible),unique=len(texts))


def next_tokens(model,batch,parts,menu,adapter):
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest
    path=str(adapter)
    if path not in model.adapters:
        model.adapters[path]=LoRARequest(path,len(model.adapters)+1,path)
    toks=[model.tok.encode(c,add_special_tokens=False) for c in MENU[menu]]
    assert all(len(z)==1 for z in toks)
    ids=[z[0] for z in toks]
    request=SamplingParams(seed=477,temperature=0.,max_tokens=1,logprobs=len(ids),logprob_token_ids=ids)
    payload=[]
    for i,c in batch:
        assert (menu==0 and not c) or (menu==1 and c in task.MORE and len(c)==1)
        tok=parts[i]+(model.ids(c) if c else [])
        assert len(tok)<model.window
        payload.append(dict(prompt_token_ids=tok))
    start=time.monotonic()
    out=model.llm.generate(payload,request,lora_request=model.adapters[path],use_tqdm=False)
    elapsed=time.monotonic()-start
    rows=[]
    for original_row,output in zip(payload,out,strict=True):
        assert original_row["prompt_token_ids"]==list(output.prompt_token_ids)
        z=output.outputs[0]
        assert len(z.token_ids)==1
        scores=[float(z.logprobs[0][idx].logprob) for idx in ids]
        assert np.isfinite(scores).all()
        rows.append(dict(score=scores,length=len(output.prompt_token_ids)))
    return rows,elapsed


def generate(model,arm,t,part):
    b=model.b
    m=meta(b,arm,t,part)
    adapter,_=trained(b,arm,t)
    texts=inputs(part)[0]
    parts=model.tok([prompt(x) for x in texts],add_special_tokens=False)["input_ids"]
    root=folder(b,arm,t,part)
    commit(root/"index.json",m)
    hashes={}
    tot=0.
    for k,i,batch in queries(part):
        dst=root/f"{k}-{i}.json"
        if not dst.exists():
            rows,seconds=next_tokens(model,batch,parts,int(k==2),adapter)
            commit(dst,dict(k=k,i=i,index=checksum(m),board=model.board,uuid=model.uuid,
                             seconds=seconds,rows=rows,requests=checksum(batch)))
        tot+=read(dst)["seconds"]
        hashes[dst.name]=identity(dst)
    receipt=dict(index=checksum(m),files=hashes)
    commit(root/"done.json",receipt)
    print(part,b,arm,t,m["observed"],m["total"],round(tot,3),checksum(receipt),flush=True)


def unfold(part,top,cond):
    texts,_,order,eligible=inputs(part)
    assert top.shape==(len(texts),4) and cond.shape==(3*len(eligible),3)
    loc=np.asarray(order)
    mask=loc[:,0]!=loc[:,1]
    ix=np.full(len(texts),-1,dtype=int)
    ix[list(eligible)]=np.arange(len(eligible))
    assert np.all(ix[loc[mask]]>=0) and (ix[loc[~mask]]<0).all()
    return top[loc],cond.reshape((-1,3,3))[ix[loc[mask]]],mask


@lru_cache(6)
def columns(b,arm,t,part):
    m=meta(b,arm,t,part)
    root=folder(b,arm,t,part)
    assert read(root/"index.json")==m
    stamp=checksum(m)
    hashes={}
    vals=[[],[]]
    costs=[dict(sequences=0,tokens=0,seconds=0.) for _ in range(3)]
    for k,i,batch in queries(part):
        dst=root/f"{k}-{i}.json"
        v=read(dst)
        hashes[dst.name]=identity(dst)
        assert (v["i"],v["k"],v["index"],v["requests"])==(i,k,stamp,checksum(batch))
        assert v["board"] in (4,5,6,7) and len(v["rows"])==len(batch)
        vals[int(k==2)].extend(x["score"] for x in v["rows"])
        costs[k]["sequences"]+=len(batch)
        costs[k]["tokens"]+=sum(x["length"] for x in v["rows"])
        costs[k]["seconds"]+=v["seconds"]
    receipt=read(root/"done.json")
    assert receipt==dict(index=stamp,files=hashes)
    assert costs[0]["sequences"]==m["observed"] and sum(z["sequences"] for z in costs)==m["total"]
    raw=unfold(part,*map(np.asarray,vals))
    assert all(np.isfinite(x).all() for x in raw)
    return raw,dict(calls=costs,receipt=checksum(receipt))


def main():
    from revisit import follow_plan as plan
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=data.SIZES)
    p.add_argument("board",type=int,choices=(4,5,6,7))
    p.add_argument("part",choices=("dev","test"))
    p.add_argument("trials",type=int,choices=data.TRIALS,nargs="+")
    a=p.parse_args()
    assert str(a.board)==os.environ["CUDA_VISIBLE_DEVICES"]
    if a.part=="dev":plan.verify()
    else:plan.gate()
    for t in a.trials:
        for arm in task.ARMS:trained(a.size,arm,t)
    model=original.Reader(a.size,a.board)
    for t in a.trials:
        for arm in task.ARMS:
            generate(model,arm,t,a.part)
            columns(a.size,arm,t,a.part)


if __name__=="__main__":
    main()
