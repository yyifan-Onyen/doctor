"""An additional ShARC wording adapter, separate from the action study."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import argparse
import time

from . import chat, sharc_sft as s
from revisit import sharc as data, ask_words as d
from revisit.engine import MODELS,identity,checksum,weights,prompt
from revisit.seal import attest,commit,read

BATCH=60
STEPS=70
RANK=16
LIMIT=768
RATE=6.e-5


def name(b):
    assert b in data.SIZES
    return f"wording-{b}-{d.SEED}"


def paths(b):
    job=name(b)
    return d.ROOT/"dataset"/job,d.ROOT/"fit"/job,data.SAVE/job


def manifest(b):
    files={k:identity(k) for k in (
        "revisit/ask_words.py","revisit/sharc_code.py","revisit/sharc.py","drsi/ask_sft.py","drsi/ask_sft.sh",
        "drsi/sharc_sft.py","drsi/chat.py","revisit/engine.py","requirements-sft.lock.txt")}
    return dict(code=files,b=b,release=data.SHA,training=checksum(d.supervised()),weights=identity(attest(b)),
                framework="LlamaFactory",upstream=s.program(),batch=BATCH,steps=STEPS,
                rank=RANK,lr=RATE,cutoff=LIMIT,micro=10 if b==4 else 5,seed=d.SEED,
                optimizer="default AdamW constant with four warmup steps, grouped lengths, no gradient checkpointing")


def tokens(b):
    folder,_,_=paths(b)
    saved=read(folder/"receipt.json")
    assert manifest(b)==saved["manifest"]
    assert saved["files"]==s.digest_tree(folder/"tokens") and saved["files"]
    assert saved["n"]==d.N==STEPS*BATCH
    return saved


def prepare(b):
    from datasets import Dataset,DatasetDict
    from transformers import AutoTokenizer
    folder,_,_=paths(b)
    if (folder/"receipt.json").exists():
        print("Checked",b,checksum(tokens(b)))
        return
    setting=manifest(b)
    assert Path(os.environ["DRSI_QWEN"])==MODELS[b]
    tok=AutoTokenizer.from_pretrained(MODELS[b],local_files_only=True)
    rows=d.supervised()
    assert len(rows)==STEPS*BATCH
    batch=[]
    digest=hashlib.sha256()
    length_in=[]
    length_out=[]
    for i in range(0,len(rows),256):
        block=rows[i:i+256]
        chat.check(tok,[dict(role="user",content=block[0][0])])
        sent=tok([prompt(x) for x,_ in block],add_special_tokens=False)["input_ids"]
        gold=tok([y for _,y in block],add_special_tokens=False)["input_ids"]
        for pre,out,(_,y) in zip(sent,gold,block,strict=True):
            assert y==tok.decode(out,clean_up_tokenization_spaces=False)
            assert tok.eos_token_id not in out and len(out)>0
            labels=out+[tok.eos_token_id]
            full=pre+labels
            length_in.append(len(pre))
            length_out.append(len(labels))
            assert len(full)<=LIMIT
            batch.append(dict(input_ids=full,attention_mask=[1]*len(full),labels=[-100]*len(pre)+labels))
            digest.update((json.dumps(full,separators=(",",":"))+"\n").encode())
    temp=folder/f"build-{os.getpid()}"
    assert not temp.exists() and not (folder/"tokens").exists()
    DatasetDict(train=Dataset.from_list(batch)).save_to_disk(str(temp))
    note=dict(manifest=setting,n=len(rows),unique=len(Counter(y for _,y in rows)),packed=digest.hexdigest(),
              input=sum(length_in),output=sum(length_out),longest=max(length_in),target=max(length_out),
              beyond=sum(n>d.LIMIT for n in length_out),files=s.digest_tree(temp))
    commit(folder/"prepared.json",note)
    temp.rename(folder/"tokens")
    commit(folder/"receipt.json",note)
    print("Packed",b,note["unique"],note["input"],note["output"],note["longest"],note["target"],note["beyond"],checksum(note))


def begin(b):
    from revisit.ask_plan import verify
    board=int(os.environ["CUDA_VISIBLE_DEVICES"])
    uuid=s.gpu(board)
    _,logs,folder=paths(b)
    assert not folder.exists() and not (logs/"begun.json").exists()
    info=dict(plan=verify(),tokens=checksum(tokens(b)),uuid=uuid,board=board,time=time.time(),pid=os.getppid())
    commit(logs/"begun.json",info)
    print("Began",b,uuid,info["plan"])


def finish(b):
    from revisit.ask_plan import verify
    _,logs,folder=paths(b)
    start=read(logs/"begun.json")
    assert start["tokens"]==checksum(tokens(b)) and start["plan"]==verify()
    history=read(folder/"trainer_state.json")
    assert history["global_step"]==STEPS and abs(history["epoch"]-1.)<1.e-5
    assert any(row.get("grad_norm",0)>0 for row in history["log_history"])
    assert all((folder/f"checkpoint-{t}"/"trainer_state.json").is_file() for t in (35,70))
    config=read(folder/"adapter_config.json")
    assert config["r"]==RANK and config["lora_alpha"]==RANK*2
    done=logs/"done.json"
    report=read(folder/"train_results.json")
    if not done.exists():
        commit(done,dict(start=checksum(start),elapsed=report["train_runtime"],loss=report["train_loss"],
                         wall=time.time()-start["time"],weights=weights(folder),history=identity(folder/"trainer_state.json")))
    out=read(done)
    assert out["weights"]==weights(folder) and out["start"]==checksum(start)
    assert out["history"]==identity(folder/"trainer_state.json")
    print("Done",b,checksum(out))


if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("stage",choices=("prepare","begin","finish"))
    opts.add_argument("size",type=int,choices=data.SIZES)
    a=opts.parse_args()
    {"prepare":prepare,"begin":begin,"finish":finish}[a.stage](a.size)
