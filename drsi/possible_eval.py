"""Unadapted four-way and binary queries on a single visible rule turn."""
import argparse
from functools import lru_cache
import os
import re
import time

import numpy as np
from . import sharc_sft
from revisit import possible as task, panel
from revisit.engine import MODELS, identity, checksum
from revisit.seal import read, commit, attest

WINDOW=2048
PANEL=96
STUB="___VISIBLE_REQUEST_00423827___"
PREFIX_DATE="2026-12-28"
SEED=27618


def path(name):
    assert name in task.READERS
    return MODELS[int(name)] if name!="oss120" else MODELS[4].parent / panel.MODELS[name]


def model_info(name):
    p=path(name)
    ref=attest(name if name=="oss120" else int(name))
    add={"template":identity(p/"chat_template.jinja")} if (p/"chat_template.jinja").exists() else {}
    return dict(name=p.name,checkpoint=identity(ref),**add)


def frame(tok,name,x):
    args=dict(reasoning_effort="low") if name=="oss120" else dict(enable_thinking=False)
    out=tok.apply_chat_template([dict(role="user",content=x)],tokenize=False,
                                add_generation_prompt=True,**args)
    if name=="oss120":
        out,k=re.subn(r"Current date: \d{4}-\d\d-\d\d","Current date: "+PREFIX_DATE,out,count=1)
        assert k==1
        # Preselect the final-answer channel like the other local panel evaluations.
        out+="<|channel|>final<|message|>"
    return out


@lru_cache(None)
def renderer(name):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(path(name),local_files_only=True)
    template=frame(tok,name,STUB)
    assert template.count(STUB)==1
    ids=[tok.encode(c,add_special_tokens=False) for c in task.TOKENS]
    assert len(set(z[0]for z in ids))==4 and all(len(z)==1 for z in ids)
    return tok,template,[z[0] for z in ids]


def batches(part):
    inputs,_=task.sequence(part)
    for i in range(0,len(inputs),PANEL):
        rows=inputs[i:i+PANEL]
        yield i,[x for group in rows for x in group]


def tokens(name,texts):
    tok,template,_=renderer(name)
    assert all(STUB not in x for x in texts)
    items=[template.replace(STUB,x) for x in texts]
    assert items[0]==frame(tok,name,texts[0])
    assert items[-1]==frame(tok,name,texts[-1])
    data=tok(items,add_special_tokens=False)["input_ids"]
    assert len(items)==len(data) and 0<min(map(len,data))<=max(map(len,data))<WINDOW
    return data


def preflight(name):
    lengths=[]
    _,tmpl,ids=renderer(name)
    for i,rows in batches("dev"):
        lengths.extend(map(len,tokens(name,rows)))
    assert len(lengths)==18048
    stats=np.reshape(lengths,(-1,8))
    return dict(ids=ids,wrapper=checksum(tmpl),model=model_info(name),
                tokens=stats.sum(0).tolist(),longest=max(lengths))


def folder(name,part):
    assert name in task.READERS and part in ("dev","test")
    return task.ROOT/"queries"/part/name


def manifest(name,part):
    from revisit import possible_plan as adm
    gate=adm.verify() if part=="dev" else adm.gate()
    return dict(name=name,model=model_info(name),prompts=task.stats(part),
                part=part,plan=gate,implementation=identity(__file__))


def collect(name,part,g):
    from vllm import LLM,SamplingParams
    meta=manifest(name,part)
    out=folder(name,part)
    commit(out/"manifest.json",meta)
    uuid=sharc_sft.gpu(g)
    _,template,ids=renderer(name)
    from revisit import possible_plan as adm
    tag=read(adm.PLAN)["check"][name]
    assert tag["wrapper"]==checksum(template) and tag["ids"]==ids
    big=name=="oss120"
    model=LLM(model=str(path(name)),max_model_len=WINDOW,max_num_seqs=112 if big else 256,
              dtype="bfloat16",gpu_memory_utilization=.94 if big else .87,
              generation_config="vllm",disable_log_stats=True,seed=SEED,enable_prefix_caching=True)
    settings=SamplingParams(seed=SEED,temperature=0.,max_tokens=1,logprobs=4,logprob_token_ids=ids)
    receipts={}
    for i,requests in batches(part):
        file=out/f"{i}.json"
        if not file.exists():
            encoded=tokens(name,requests)
            payload=[dict(prompt_token_ids=z) for z in encoded]
            start=time.perf_counter()
            batch=model.generate(payload,settings,use_tqdm=False)
            elapsed=time.perf_counter()-start
            logits=[]
            for ix,response in zip(encoded,batch,strict=True):
                assert list(response.prompt_token_ids)==ix
                y=response.outputs[0]
                assert len(y.token_ids)==1
                logits.append([float(y.logprobs[0][j].logprob) for j in ids])
            assert np.isfinite(logits).all()
            commit(file,dict(begin=i,manifest=checksum(meta),board=g,uuid=uuid,seconds=elapsed,
                             prompts=checksum(requests),tokens=checksum(encoded),
                             lengths=[len(x) for x in encoded],scores=logits))
        receipts[file.name]=identity(file)
        print(name,part,i,len(requests),round(read(file)["seconds"],2),flush=True)
    commit(out/"complete.json",dict(files=receipts,manifest=checksum(meta)))
    print(columns(name,part)[1])


def columns(name,part):
    out=folder(name,part)
    meta=manifest(name,part)
    assert read(out/"manifest.json")==meta
    stamps={}
    z=[]
    lengths=[]
    seconds=0.
    for i,items in batches(part):
        file=out/f"{i}.json"
        r=read(file)
        stamps[file.name]=identity(file)
        assert r["begin"]==i and r["manifest"]==checksum(meta)
        assert r["prompts"]==checksum(items) and len(r["scores"])==len(items)==len(r["lengths"])
        assert r["board"] in (4,5,6,7) and len(r["uuid"])>=32
        assert min(r["lengths"])>0 and max(r["lengths"])<WINDOW
        z.extend(r["scores"])
        lengths.extend(r["lengths"])
        seconds+=r["seconds"]
    doc=read(out/"complete.json")
    assert doc==dict(files=stamps,manifest=checksum(meta))
    inputs,order=task.sequence(part)
    scores=np.asarray(z,dtype=float)
    assert scores.shape==(8*len(inputs),4) and np.isfinite(scores).all()
    vals=scores.reshape(len(inputs),8,4)[list(order)]
    counts=np.reshape(lengths,(len(inputs),8)).sum(0).tolist()
    effort=dict(seconds=seconds,tokens=counts,calls=len(lengths),receipt=checksum(doc))
    if part=="dev":
        from revisit import possible_plan as adm
        assert counts==read(adm.PLAN)["check"][name]["tokens"]
    return vals,effort


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("part",choices=("dev","test","audit"))
    p.add_argument("reader",choices=task.READERS)
    p.add_argument("board",type=int,choices=(4,5,6,7))
    a=p.parse_args()
    if a.part=="audit":print(preflight(a.reader))
    else:collect(a.reader,a.part,a.board)
