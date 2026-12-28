"""Score the finite inventory of locally renamed chain prompts once per model."""
import argparse
import os
import time
from . import efficient, link_cases as cases, link_reader, policy, seal
from .engine import RUN, MODELS, identity, prompt, checksum
from .record import public
from drsi import chat

ROOT = RUN/"link-keys"
VIEWS = policy.SYMMETRIC[0]


def inventory():
    rows,ix=cases.matched("dev")
    out = set()
    for j in ix[:2]:
        assert rows[j]["variant"]==j%2
        for k in cases.DEPTH:
            for bits in cases.exchanges(k):
                turn=cases.rewrite(public(rows[j]),j%2,k,bits)
                for view in VIEWS:
                    out.add(policy.query(turn,"key",view).text)
    assert len(out)==sum(2**n for n in cases.DEPTH.values())*2*len(VIEWS)
    return sorted(out)


def scope():
    return dict(views=VIEWS,prompts=checksum(inventory()),depth=cases.DEPTH,
                code={m:identity("revisit/"+m+".py") for m in
                      ["link_reader","link_cases","link_keys","policy","record","engine"]},
                renderer=identity("drsi/chat.py"),batch=12,
                account=checksum(efficient.scope()),model="both-joint-approved",
                seeds=efficient.SEEDS,scope="all level 2 sources, no other levels")


def register():
    stamp=scope()
    seal.commit(ROOT/"inventory.json",stamp)
    print(len(inventory()),checksum(stamp),flush=True)


def run(b):
    from .author2 import hardware
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    hardware({4:4,8:5}[b])
    model=MODELS[b]
    assert os.environ["DRSI_QWEN"]==str(model)
    seal.attest(b)
    path=ROOT/f"{b}.json"
    texts=inventory()
    stamp=scope()
    assert checksum(seal.read(ROOT/"inventory.json"))==checksum(stamp)
    if path.exists():
        assert seal.read(path)["design"]==checksum(stamp)
        print("Existing inventory",b)
        return
    tok=AutoTokenizer.from_pretrained(model,padding_side="left")
    chat.check(tok,[dict(role="user",content=texts[0])])
    ids=[tok.encode(x,add_special_tokens=False) for x in "AB"]
    assert list(map(len,ids))==[1,1]
    net=AutoModelForCausalLM.from_pretrained(model,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    answers={}
    tick=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(texts),stamp["batch"]):
            chunk=texts[i:i+stamp["batch"]]
            inputs=tok(list(map(prompt,chunk)),add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
            scores=net(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,[x[0] for x in ids]].float()
            assert torch.isfinite(scores).all()
            answers.update(zip(chunk,scores.tolist(),strict=True))
    elapsed=time.monotonic()-tick
    assert list(answers)==texts
    result=dict(design=checksum(stamp),model=b,scores=answers,seconds=elapsed,peak=torch.cuda.max_memory_allocated())
    seal.commit(path,result)
    print(b,len(answers),elapsed,result["peak"],checksum(result))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("register","run"))
    p.add_argument("size",nargs="?",type=int,choices=(4,8))
    a=p.parse_args()
    if a.mode=="register":register()
    else:run(a.size)

