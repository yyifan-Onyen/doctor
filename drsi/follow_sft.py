"""Token and run receipts for unmodified LlamaFactory experiments on ShARC with two-token targets."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from . import chat
from revisit import sharc as data
from revisit import follow_cells as code
from revisit.engine import MODELS,identity,checksum,weights,prompt
from revisit.seal import attest,commit,read

TRAIN= code.ROOT/"lora"
BATCH=110
STEPS=199
LIMIT=768
RATE=6e-5
RANK=16
MAX_ASSIGNMENTS=32768


def name(b,t,arm):
    assert b in data.SIZES and t in data.TRIALS and arm in code.ARMS
    return f"continuation-{b}-{arm}-{t}"


def train_id(arm,t):
    return t if arm==code.PERM else data.TRIALS[0]


def source(b,t,arm):
    return TRAIN/"inputs"/name(b,train_id(arm,t),arm)


def files():
    return {s:identity(s) for s in ("revisit/sharc.py","revisit/sharc_code.py","revisit/follow_cells.py","drsi/follow_sft.py",
          "drsi/follow_sft.sh","drsi/chat.py","revisit/engine.py","requirements-sft.lock.txt")}


def program():
    vendor=Path("third_party/LlamaFactory")
    rev=subprocess.check_output(["git","-C",str(vendor),"rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","-C",str(vendor),"status","--porcelain","--untracked-files=no"],text=True)
    assert not dirty,dirty[:140]
    return rev


def paths(b,t,arm):
    job=name(b,t,arm)
    return TRAIN/"logs"/job,data.SAVE/job


def manifest(b,t,arm):
    return dict(code=files(),dataset=data.SHA,model=identity(attest(b)),tag=name(b,t,arm),upstream=program(),
                framework="LlamaFactory",batch=BATCH,steps=STEPS,rank=RANK,lr=RATE,cutoff=LIMIT)


def digest_tree(root):
    return {str(p.relative_to(root)):identity(p) for p in sorted(root.rglob("*")) if p.is_file()}


def token_receipt(b,t,arm):
    root=source(b,t,arm)
    spec=read(root/"receipt.json")
    assert spec["manifest"]==manifest(b,train_id(arm,t),arm)
    assert spec["files"]==digest_tree(root/"tokens") and spec["files"]
    assert spec["rows"]==BATCH*STEPS and spec["output"]==spec["assigned"]==code.N+code.ALTERNATIVES
    return spec


def prepare(b,t,arm):
    from transformers import AutoTokenizer
    from datasets import Dataset,DatasetDict
    base=source(b,t,arm)
    if (base/"receipt.json").exists():
        print("Verified dataset",base,checksum(token_receipt(b,t,arm)),flush=True)
        return
    t=train_id(arm,t)
    info=manifest(b,t,arm)
    assert Path(os.environ["DRSI_QWEN"])==MODELS[b]
    tok=AutoTokenizer.from_pretrained(MODELS[b],local_files_only=True)
    label={k:tok.encode(k,add_special_tokens=False) for k in code.token_strings()}
    assert len({a[0] for a in label.values()})==len(label) and all(len(v)==1 for v in label.values())
    for i in data.LETTERS[:3]:
        for j in data.LETTERS[:3]:
            assert tok.encode(i+" "+j,add_special_tokens=False)==label[i]+label[" "+j]
    rows=code.training(arm,t)
    assert len(rows)==BATCH*STEPS==21890 and sum(r.observations for r in rows)<=MAX_ASSIGNMENTS
    batch=[]
    digest=hashlib.sha256()
    for i in range(0,len(rows),256):
        now=rows[i:i+256]
        chat.check(tok,[dict(role="user",content=now[0].text)])
        ids=tok([prompt(r.text) for r in now],add_special_tokens=False)["input_ids"]
        for tokens,r in zip(ids,now,strict=True):
            y=label[r.output[0]]
            if r.observations==2:
                y=y+label[r.output[1:]]
            assert len(y)==r.observations and len(y)==len(r.output.split())
            assert tok.decode(y)==r.output
            full=tokens+y
            assert len(full)<=LIMIT and tokens[-1]==tok.encode("\n\n",add_special_tokens=False)[0]
            batch.append(dict(input_ids=full,attention_mask=[1]*len(full),labels=[-100]*len(tokens)+y))
            digest.update((json.dumps(full,separators=(",",":"))+"\n").encode())
    temp=base/f"building-{os.getpid()}"
    assert not temp.exists() and not (base/"tokens").exists()
    DatasetDict(train=Dataset.from_list(batch)).save_to_disk(str(temp))
    lengths=[len(z["input_ids"])-r.observations for z,r in zip(batch,rows,strict=True)]
    meta=dict(manifest=info,rows=len(batch),assigned=sum(x.observations for x in rows),
            distinct=len({x.text for x in rows}),counts=dict(Counter(x.output for x in rows)),
            targets=checksum([r.output for r in rows]),input=sum(lengths),output=sum(r.observations for r in rows),maximum_input=max(lengths),packed=digest.hexdigest(),
            prompt=checksum([r.text for r in rows]),files=digest_tree(temp))
    commit(base/"prepared.json",meta)
    temp.rename(base/"tokens")
    commit(base/"receipt.json",meta)
    print("Prepared",name(b,t,arm),meta["rows"],meta["input"],meta["maximum_input"],meta["assigned"],checksum(meta),flush=True)


def gpu(board):
    import torch
    assert board in (4,5,6,7) and os.environ["CUDA_VISIBLE_DEVICES"]==str(board)
    actual=subprocess.check_output(["nvidia-smi","-i",str(board),"--query-gpu=uuid","--format=csv,noheader"],text=True)
    uuid=actual.strip().lower().removeprefix("gpu-")
    assert torch.cuda.device_count()==1
    assert str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")==uuid
    return uuid


def run_spec(b,t,arm,micro):
    assert BATCH%micro==0 and micro in (5,10,22)
    inputs=token_receipt(b,t,arm)
    return dict(release=manifest(b,t,arm),tokens=checksum(inputs),micro=micro,accumulate=BATCH//micro,
                seed=t,adapter="all",schedule="constant_with_warmup",warmup=8,pad_group=True)


def start(b,t,arm,micro):
    board=int(os.environ["CUDA_VISIBLE_DEVICES"])
    uuid=gpu(board)
    cells,path=paths(b,t,arm)
    assert not path.exists() and not (cells/"begun.json").exists()
    info=run_spec(b,t,arm,micro)
    commit(cells/"begun.json",dict(info=info,board=board,uuid=uuid,time=time.time(),pid=os.getppid()))
    print("Begin",path,checksum(info),uuid,flush=True)


def finish(b,t,arm,micro):
    cells,path=paths(b,t,arm)
    receipt=read(cells/"begun.json")
    assert receipt["info"]==run_spec(b,t,arm,micro)
    done=cells/"done.json"
    states=read(path/"trainer_state.json")
    recorded=read(path/"train_results.json")
    history=states["log_history"]
    assert states["global_step"]==STEPS and abs(states["epoch"]-1.)<1e-5
    assert any(line.get("grad_norm",0)>0 for line in history)
    assert all((path/f"checkpoint-{s}"/"trainer_state.json").is_file() for s in (50,100,150))
    config=read(path/"adapter_config.json")
    assert config["r"]==RANK and config["lora_alpha"]==2*RANK
    if not done.is_file():
        info=dict(start=checksum(receipt),weights=weights(path),history=identity(path/"trainer_state.json"),
                  elapsed=recorded["train_runtime"],wall=time.time()-receipt["time"],loss=recorded["train_loss"])
        commit(done,info)
    assert read(done)["weights"]==weights(path) and read(done)["start"]==checksum(receipt)
    print("Completed",path,checksum(read(done)),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("action",choices=("prepare","start","finish","index"))
    a.add_argument("size",type=int,choices=data.SIZES)
    a.add_argument("trial",type=int,choices=data.TRIALS)
    a.add_argument("arm",choices=code.ARMS)
    a.add_argument("micro",type=int)
    args=a.parse_args()
    if args.action=="index":print(source(args.size,args.trial,args.arm))
    elif args.action=="prepare":prepare(args.size,args.trial,args.arm)
    else:
        fn=start if args.action=="start" else finish
        fn(args.size,args.trial,args.arm,args.micro)
