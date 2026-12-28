"""Separate LlamaFactory study using one example per training prefix."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time

from . import chat, sharc_sft as reference
from revisit import sole_reply as batch_set
from revisit import sharc as data
from revisit import sharc_code as code
from revisit.engine import MODELS,identity,checksum,weights,prompt
from revisit.seal import attest,commit,read

TRAIN=batch_set.ROOT/"fit"
BATCH=33
STEPS=101
LIMIT=768
RATE=6e-5
RANK=16
MAX_ASSIGNMENTS=32768


def name(b,t,arm):
    assert b in data.SIZES and t in data.TRIALS and arm in batch_set.ARMS
    return f"one-{b}-{arm}-{t}"


def train_id(arm,t):
    return 27 if arm=="linked" else t


def source(b,t,arm):
    return TRAIN/"inputs"/name(b,train_id(arm,t),arm)


def files():
    return dict(reference.files(),**{s:identity(s) for s in
                ("revisit/sole_reply.py","drsi/sole_fit.py","drsi/sole_fit.sh")})


def paths(b,t,arm):
    job=name(b,t,arm)
    return TRAIN/"logs"/job,data.SAVE/"one-row"/job


def manifest(b,t,arm):
    return dict(code=files(),dataset=data.SHA,model=identity(attest(b)),tag=name(b,t,arm),upstream=reference.program(),
                framework="LlamaFactory",batch=BATCH,steps=STEPS,rank=RANK,lr=RATE,cutoff=LIMIT)


def digest_tree(root):
    return {str(p.relative_to(root)):identity(p) for p in sorted(root.rglob("*")) if p.is_file()}


def token_receipt(b,t,arm):
    root=source(b,t,arm)
    spec=read(root/"receipt.json")
    assert spec["manifest"]==manifest(b,train_id(arm,t),arm)
    assert spec["files"]==digest_tree(root/"tokens") and spec["files"]
    assert spec["rows"]==BATCH*STEPS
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
    label={k:tok.encode(k,add_special_tokens=False) for k in code.ALPHABET}
    assert len({a[0] for a in label.values()})==len(label) and all(len(v)==1 for v in label.values())
    rows=batch_set.training(arm,t)
    assert len(rows)==BATCH*STEPS==batch_set.N and sum(r.observations for r in rows)<=MAX_ASSIGNMENTS
    assert len({x.text for x in rows})==len(rows)
    batch=[]
    digest=hashlib.sha256()
    for i in range(0,len(rows),256):
        now=rows[i:i+256]
        chat.check(tok,[dict(role="user",content=now[0].text)])
        ids=tok([prompt(r.text) for r in now],add_special_tokens=False)["input_ids"]
        for tokens,r in zip(ids,now,strict=True):
            y=label[r.output]
            full=tokens+y
            assert len(full)<=LIMIT and tokens[-1]==tok.encode("\n\n",add_special_tokens=False)[0]
            batch.append(dict(input_ids=full,attention_mask=[1]*len(full),labels=[-100]*len(tokens)+y))
            digest.update((json.dumps(full,separators=(",",":"))+"\n").encode())
    temp=base/f"building-{os.getpid()}"
    assert not temp.exists() and not (base/"tokens").exists()
    DatasetDict(train=Dataset.from_list(batch)).save_to_disk(str(temp))
    lengths=[len(z["input_ids"])-1 for z in batch]
    meta=dict(manifest=info,rows=len(batch),assigned=sum(x.observations for x in rows),
            distinct=len({x.text for x in rows}),counts=dict(Counter(x.output for x in rows)),
            input=sum(lengths),output=len(batch),maximum_input=max(lengths),packed=digest.hexdigest(),
            prompt=checksum([r.text for r in rows]),files=digest_tree(temp))
    commit(base/"prepared.json",meta)
    temp.rename(base/"tokens")
    commit(base/"receipt.json",meta)
    print("Prepared",name(b,t,arm),meta["rows"],meta["input"],meta["maximum_input"],meta["assigned"],checksum(meta),flush=True)


def run_spec(b,t,arm,micro):
    assert BATCH%micro==0 and micro==(11 if b==4 else 3)
    inputs=token_receipt(b,t,arm)
    return dict(release=manifest(b,t,arm),tokens=checksum(inputs),micro=micro,accumulate=BATCH//micro,
                seed=t,adapter="all",schedule="constant_with_warmup",warmup=4,pad_group=True)


def start(b,t,arm,micro):
    from revisit.sole_plan import verify
    verify()
    board=int(os.environ["CUDA_VISIBLE_DEVICES"])
    uuid=reference.gpu(board)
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
    assert all((path/f"checkpoint-{s}"/"trainer_state.json").is_file() for s in (50,100))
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
    a.add_argument("arm",choices=batch_set.ARMS)
    a.add_argument("micro",type=int)
    args=a.parse_args()
    if args.action=="index":print(source(args.size,args.trial,args.arm))
    elif args.action=="prepare":prepare(args.size,args.trial,args.arm)
    else:
        fn=start if args.action=="start" else finish
        fn(args.size,args.trial,args.arm,args.micro)

