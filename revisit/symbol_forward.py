"""Single-card remeasurement for the intervention on phrase order and symbols."""
import argparse
from pathlib import Path
import time

from drsi import chat
from . import symbol_cases as exp, seal
from .author2 import hardware
from .engine import MODELS, checksum, identity, prompt

BATCH=32
WIDTH=768
GROUP=64


def folder(b):
    return exp.ROOT/"responses"/str(b)


def pack(b,texts):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODELS[b],local_files_only=True,padding_side="left")
    chat.check(tok,[dict(role="user",content=texts[0])])
    labels=[tok.encode(c,add_special_tokens=False)for c in "AB"]
    assert all(len(x)==1 for x in labels)
    flat=[x[0]for x in labels]
    assert flat[0]!=flat[1]
    encoded=tok([prompt(p) for p in texts],add_special_tokens=False,padding=False,return_attention_mask=False)["input_ids"]
    counts=list(map(len,encoded))
    assert len(texts)==len(counts) and 1<min(counts)<=max(counts)<=WIDTH
    assert len({x[-1]for x in encoded})==1
    order=sorted(range(len(counts)),key=lambda j:(counts[j],checksum(texts[j])))
    packed=[order[j:j+BATCH]for j in range(0,len(texts),BATCH)]
    print(b,len(counts),min(counts),max(counts),sum(counts),len(packed),"labels",flat,flush=True)
    return tok,flat,encoded,packed


def stamp(b,plan,texts,answer,ids,batches):
    path=seal.ROOT/f"checkpoint-{b}.json"
    return dict(version=plan,code=identity(Path(__file__)),texts=checksum(texts),batch=checksum(batches),
                labels=answer,size=b,weights=identity(path),tokens=checksum([checksum(t)for t in ids]))


def run(b,gpu):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    hardware(gpu)
    assert seal.checkpoint(MODELS[b])==seal.read(seal.ROOT/f"checkpoint-{b}.json")
    texts,plan=exp.proof(b)
    tok,label,ids,batches=pack(b,texts)
    meta=stamp(b,plan,texts,label,ids,batches)
    d=folder(b)
    seal.commit(d/"input.json",meta)
    torch.cuda.set_per_process_memory_fraction(.30,device=0)
    torch.manual_seed(17413)
    start=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(MODELS[b],local_files_only=True,dtype=torch.bfloat16,
                                               attn_implementation="sdpa",device_map={"":0})
    model.eval()
    assert not model.training
    with torch.inference_mode():
        chunks=[]
        for j in range(0,len(batches),GROUP):
            path=d/f"block-{j:04d}.json"
            block=batches[j:j+GROUP]
            if not path.is_file():
                scores=[]
                for idx in block:
                    w=max(len(ids[i])for i in idx)
                    count=torch.tensor([len(ids[i])for i in idx],device="cuda")
                    matrix=[[tok.pad_token_id]*(w-len(ids[i]))+ids[i]for i in idx]
                    inputs=torch.tensor(matrix,device="cuda")
                    valid=(torch.arange(w,device="cuda")[None,:]>=w-count[:,None]).long()
                    pos=(valid.cumsum(-1)-1).clamp(min=0)
                    out=model(input_ids=inputs,attention_mask=valid,position_ids=pos,use_cache=False,logits_to_keep=1)
                    value=out.logits[:,0,label].float()
                    assert value.shape==(len(idx),2) and torch.isfinite(value).all()
                    scores.extend(value.cpu().tolist())
                    del out
                seal.commit(path,dict(plan=plan,index=checksum(block),scores=scores))
            have=seal.read(path)
            assert have["plan"]==plan and have["index"]==checksum(block)
            assert len(have["scores"])==sum(map(len,block))
            chunks.append(identity(path))
            print(b,j+len(block),len(batches),round(time.monotonic()-start,2),
                  "peak GiB",round(torch.cuda.max_memory_reserved()/2**30,3),flush=True)
    receipt=dict(inputs=checksum(meta),chunks=chunks,torch=str(torch.__version__),transformers=transformers.__version__)
    seal.commit(d/"receipt.json",receipt)
    print("complete",b,checksum(receipt),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=exp.SIZES)
    p.add_argument("gpu",type=int,choices=(4,5))
    p.add_argument("--layout",action="store_true")
    a=p.parse_args()
    if a.layout:pack(a.size,exp.inputs(a.size))
    else:run(a.size,a.gpu)
