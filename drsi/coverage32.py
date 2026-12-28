"""Positive supervision with complete exploration of a finite action menu."""

import argparse
import json
import os
import random
import time

from . import chat
from revisit.engine import MODELS, RUN, WEIGHTS, checksum, identity, prompt, weights
from revisit.make import load
from revisit.policy import menu
from revisit.record import LETTERS, grade, public

HERE=RUN/"coverage32"
TRIALS=(27,37,47)
TRAIN_SIZE=32768
STEPS=32
BATCH=256


def label(b,t):
    assert b in (4,8) and t in TRIALS
    return f"coverage32-{b}-{t}"


def spec():
    files=(
        "drsi/coverage32.py","drsi/coverage32.sh","drsi/coverage_eval.py","drsi/coverage_eval.sh","drsi/last_question.py","drsi/last_question.sh",
        "revisit/coverage32.py","revisit/action_support.py","drsi/chat.py","revisit/make.py",
        "revisit/engine.py","revisit/record.py","revisit/policy.py","revisit/measure.py",
    )
    return dict(files={p:identity(p) for p in files},trials=list(TRIALS),steps=STEPS,batch=BATCH,train=TRAIN_SIZE,
                sizes=[4,8],arms=["observed","enumerated"],source=checksum(load("fit")),
                mapping={"4":4,"8":5},feedback={"observed":32768,"enumerated":7680})


def verify():
    assert spec()==json.loads((HERE/"design.json").read_text())


def once(path,data):
    if not path.exists():
        tmp=path.with_suffix(f".{os.getpid()}.part")
        tmp.write_text(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+"\n")
        try:
            os.link(tmp,path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    assert json.loads(path.read_bytes())==data


def enumerate_menu(rows):
    # The collector knows only the action alphabet. The simulator returns
    # the same binary reward as for a sample from the frozen policy.
    choices=[(i,c) for i in range(len(rows)) for c in LETTERS]
    rewards=[grade(rows[i],c)["hit"] for i,c in choices]
    accepted={i:c for (i,c),ok in zip(choices,rewards,strict=True) if ok}
    assert len(rows)==len(accepted)==sum(rewards) and len(choices)==7680
    return accepted,choices,rewards


def prepare(b,t):
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    tag=label(b,t)
    storage=HERE/tag
    storage.mkdir(parents=True,exist_ok=True)
    rows=load("fit")
    accepted,chosen,rewards=enumerate_menu(rows)
    tok=AutoTokenizer.from_pretrained(str(MODELS[b]),local_files_only=True)
    records={}
    for i,y in accepted.items():
        p=menu(public(rows[i]),"base")
        chat.check(tok,[dict(role="user",content=p)])
        x=tok.encode(prompt(p),add_special_tokens=False)
        code=tok.encode(y,add_special_tokens=False)
        assert len(code)==1 and len(x)+1<=768
        records[i]=dict(input_ids=x+code,labels=[-100]*len(x)+code,attention_mask=[1]*(len(x)+1))
    randomizer=random.Random(t)
    order=[]
    while len(order)<TRAIN_SIZE:
        order+=randomizer.sample(sorted(records),len(records))
    order=order[:TRAIN_SIZE]
    once(storage/"collection.json",dict(design=checksum(spec()),observations=chosen_as_lists(chosen),
                                         rewards=rewards,indices=order,ids=checksum(records)))
    path=storage/"tokens"
    if not path.exists():
        train=[records[i] for i in order]
        tmp=storage/f"encode-{os.getpid()}"
        DatasetDict(train=Dataset.from_list(train)).save_to_disk(str(tmp))
        tmp.rename(path)
    print(tag,len(records),"supervised prompts",len(chosen),"binary feedback",flush=True)


def chosen_as_lists(chosen):
    return [[i,c] for i,c in chosen]


def check(b,t):
    from revisit.author2 import hardware

    hardware({4:4,8:5}[b])
    assert os.environ["DRSI_QWEN"]==str(MODELS[b])
    folder=HERE/label(b,t)
    d=json.loads((folder/"collection.json").read_bytes())
    accepted,trace,y=enumerate_menu(load("fit"))
    assert d["design"]==checksum(spec()) and d["observations"]==chosen_as_lists(trace) and d["rewards"]==y
    assert len(d["indices"])==TRAIN_SIZE and len(set(d["indices"]))==len(accepted)
    once(folder/"launch.json",dict(start=time.time(),pid=os.getppid(),gpu=os.environ["CUDA_VISIBLE_DEVICES"]))


def finalize(b,t):
    tag=label(b,t)
    model=WEIGHTS/tag
    directory=HERE/tag
    state=json.loads((model/"trainer_state.json").read_bytes())
    assert state["global_step"]==STEPS
    training=[v for v in state["log_history"] if "grad_norm" in v]
    assert len(training)==STEPS and max(v["grad_norm"] for v in training)>0
    reference=json.loads((WEIGHTS/f"sft-{b}-{t}"/"checkpoint-32"/"trainer_state.json").read_bytes())
    rates=[v["learning_rate"] for v in reference["log_history"] if "grad_norm" in v]
    assert rates==[v["learning_rate"] for v in training]
    stats=json.loads((model/"train_results.json").read_bytes())
    assert weights(model)[0]==weights(model/"checkpoint-32")[0]
    once(directory/"done.json",dict(size=b,seed=t,tag=tag,config=checksum(spec()),steps=STEPS,
                                    weights=weights(model),collection=identity(directory/"collection.json"),
                                    observed=weights(WEIGHTS/f"sft-{b}-{t}"/"checkpoint-32"),
                                    seconds=stats["train_runtime"],log=training))
    print("Verified",tag,stats["train_runtime"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("job",choices=("prepare","start","finalize"))
    p.add_argument("b",type=int,choices=(4,8))
    p.add_argument("t",type=int,choices=TRIALS)
    a=p.parse_args()
    verify()
    {"prepare":prepare,"start":check,"finalize":finalize}[a.job](a.b,a.t)

