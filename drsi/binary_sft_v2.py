"""Versioned preparation of binary demonstrations and audited publication.

The original prepare_sft shadows the imported label function with its
one-token variable. Reuse the frozen sampler and name the token ids
explicitly. No GRPO program or trainer implementation is changed.
"""
import argparse
import json
import os
import random
import time

from drsi import chat
from drsi.binary_scope import ARMS,BATCH,LETTERS,inputs,label,sample_pool
from drsi.last_question import schedule
from revisit.engine import MODELS,RUN,WEIGHTS,cached,checksum,identity,prompt,weights
from revisit.make import load
from revisit.record import public,grade,read
from revisit.fusion import question,letter_index
from revisit.author2 import hardware


DATA=RUN/"binary-sft-v2"
HUB=RUN/"adaptation"
FIXED={"py":"70d167c964a36209a16b1d82a3cca53a398f72948ff057233e1fd687d521097c",
       "sh":"32b10eaa87303ceca28ad90c88b58b6d9864f4d702869be9d6ea0c938949e9b6"}


def write_once(f,x):
    f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():
        assert json.loads(f.read_bytes())==x,f
        return
    temp=f.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
    try:os.link(temp,f)
    finally:temp.unlink()


def contract(b,t,tag):
    for ext,h in FIXED.items():
        assert identity("drsi/binary_scope."+ext)==h
    assert b in (4,8) and t in (27,37,47) and tag in ARMS
    assert os.environ["DRSI_QWEN"]==str(MODELS[b])
    files=["drsi/last_question.py","drsi/binary_scope.py","drsi/binary_scope.sh","revisit/fusion.py",
           "drsi/chat.py","revisit/record.py","revisit/policy.py","drsi/binary_sft_v2.py","drsi/binary_sft_v2.sh"]
    label_id=f"sft-{b}-{t}-{tag}"
    args=dict(action="sft",b=b,seed=t,tag=tag,name=label_id,micro=128//b,steps=128,gc=False,lr=3e-5)
    return label_id,args,{s:identity(s) for s in files}


def prepare(b,t,tag):
    from transformers import AutoTokenizer
    from datasets import Dataset,DatasetDict
    name,args,code=contract(b,t,tag)
    rows=load("fit")
    storage=DATA/name
    text,rewards=inputs(rows,tag)
    observed=cached(b,"fit",label(tag))
    budget=sample_pool(rows,observed,t,128,rewards)
    assert len(budget)==32768==128*BATCH
    expected=[i for i in schedule(t,len(rows),128) for _ in range(8)]
    # Independent reconstruction of the selected action and reward.
    assignments=[]
    for i,r in enumerate(rows):
        turn=public(r)
        mapping=question(turn,tag)
        assert text[i]==mapping.text
        actions={c:read(turn).legal()[letter_index(mapping.orient,c)] for c in LETTERS}
        assignments.append({c:grade(r,z)["hit"] for c,z in actions.items()})
    assert all(i==j and assignments[i][c]==w for (i,c,w),j in zip(budget,expected,strict=True))
    correct={i:c for i,c,w in budget if w}
    assert correct and all(rewards[i][c] for i,c in correct.items())
    spec=dict(args=args,data=checksum(rows),code=code,draws=len(budget),passed=sum(v[2] for v in budget),
              unique=len(correct),pool_hash=checksum(budget),execution="binary-sft-v2")
    write_once(storage/"spec.json",spec)
    write_once(storage/"pool.json",[list(x) for x in budget])
    path=storage/"tokens"
    if path.exists():
        assert (storage/"counts.json").is_file()
        print("Verified prepared dataset",name,len(correct),flush=True)
        return
    tok=AutoTokenizer.from_pretrained(str(MODELS[b]))
    records={}
    for i,c in correct.items():
        p=text[i]
        chat.check(tok,[dict(role="user",content=p)])
        x=tok.encode(prompt(p),add_special_tokens=False)
        token_ids=tok.encode(c,add_special_tokens=False)
        assert len(token_ids)==1 and len(x)+1<=768
        records[i]=dict(input_ids=x+token_ids,labels=[-100]*len(x)+token_ids,attention_mask=[1]*(len(x)+1))
    rng=random.Random(t)
    order=[]
    while len(order)<len(budget):
        order+=rng.sample(sorted(records),len(records))
    train=[records[i] for i in order[:len(budget)]]
    tmp=storage/"encode"
    assert not tmp.exists()
    DatasetDict(train=Dataset.from_list(train)).save_to_disk(str(tmp))
    lengths=[len(z["input_ids"])-1 for z in train]
    write_once(storage/"counts.json",dict(input=sum(lengths),output=len(train)))
    write_once(storage/"lengths.json",dict(minimum=min(lengths),maximum=max(lengths),
                mean=sum(lengths)/len(lengths),positions=checksum(order[:len(budget)])))
    tmp.rename(path)
    print(name,"passed",spec["passed"],"distinct",len(correct),"tokens",sum(lengths),"maximum",max(lengths),flush=True)


def start(b,t,tag):
    name,args,code=contract(b,t,tag)
    hardware({4:4,8:5}[b])
    assert (DATA/name/"tokens").is_dir()
    assert not (WEIGHTS/"binary-sft-v2"/name).exists()
    assert all(not (HUB/name/n).exists() for n in ("done.json","spec.json","pool.json","counts.json"))
    spec=json.loads((DATA/name/"spec.json").read_bytes())
    assert spec["code"]==code and spec["args"]==args
    write_once(DATA/name/"launch.json",dict(pid=os.getppid(),started=time.time(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                                           run=os.environ["DRSI_RUN"],spec=checksum(spec)))


def finalize(b,t,tag):
    name,args,code=contract(b,t,tag)
    storage=DATA/name
    path=WEIGHTS/"binary-sft-v2"/name
    info=json.loads((storage/"spec.json").read_bytes())
    assert info["code"]==code and info["args"]==args
    stamp=json.loads((storage/"launch.json").read_bytes())
    assert stamp["spec"]==checksum(info)
    if not (storage/"done.json").exists():
        state=json.loads((path/"trainer_state.json").read_text())
        assert state["global_step"]==128 and any(q.get("grad_norm",0)>0 for q in state["log_history"])
        assert all((path/f"checkpoint-{j}"/"trainer_state.json").exists() for j in (32,64,96,128))
        final=json.loads((path/"train_results.json").read_text())
        end=time.time()
        write_once(storage/"done.json",dict(steps=128,feedback=32768,adapter=str(path),
                weights=weights(path),history=state["log_history"],seconds=final["train_runtime"],end=end,
                start=stamp["started"],total_seconds=end-stamp["started"],revision=stamp["run"]))
    assert weights(path)==json.loads((storage/"done.json").read_bytes())["weights"]
    # The common index reads only these immutable copies. Preserve
    # the original failed launch and pid and never replace any data.
    for key in ("spec","pool","counts","done"):
        f=storage/f"{key}.json"
        write_once(HUB/name/f.name,json.loads(f.read_bytes()))
        assert identity(f)==identity(HUB/name/f.name)
    print("Verified and indexed",name,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("prepare","start","finalize"))
    p.add_argument("b",type=int,choices=(4,8))
    p.add_argument("trial",type=int,choices=(27,37,47))
    p.add_argument("tag",choices=ARMS)
    a=p.parse_args()
    {"prepare":prepare,"start":start,"finalize":finalize}[a.stage](a.b,a.trial,a.tag)
