"""Development log loss of the correct interpretation, with both facts always disclosed."""
import argparse
import os
from pathlib import Path
from statistics import mean
from ..benchmark import SYSTEM,STATES,LETTERS,start,response,form
from ..study import OUT,DATA,CHECKPOINT,SEEDS,read,immutable,filehash
from ..results import write_csv
from ... import chat
from ...interview import msg


def register():
    immutable(OUT/"confidence-protocol.json",dict(parent=filehash(OUT/"protocol.json"),source=filehash(Path(__file__)),
        timing="Secondary diagnostic after the first seed's early development points; no test labels are used.",
        design="Fix both target questions and their patient answers. Compute Transformers/PEFT next-token logits for all nine legal form labels, normalized within this menu.",
        outcome="Mean negative log probability in nats per development case, Brier score over nine choices and top-1 accuracy. Average within activity first. No fitting or temperature scaling.",
        checkpoints="Raw and each sixth update of all three on-policy seeds. Contrast with endpoint frozen and verified variants."))

def prompt(c):
    q0,q1=2*c["target"],2*c["target"]+1
    h=[msg("system",SYSTEM),msg("user",start(c)),msg("assistant",LETTERS[c["menus"][0].index(q0)]),
       msg("user",response(c,[q0],0)),msg("assistant",LETTERS[c["menus"][1].index(q1)]),
       msg("user",response(c,[q0,q1],1)+"\n"+form(c))]
    goal=c["forms"].index(STATES.index(tuple(c["truth"])))
    return h,goal


def main(gpu):
    os.environ["CUDA_VISIBLE_DEVICES"]=str(gpu)
    import subprocess
    free=int(subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True))
    if free<18000: raise RuntimeError("Insufficient headroom for the independent development scorer")
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForCausalLM
    model=os.environ["DRSI_QWEN"]
    tok=AutoTokenizer.from_pretrained(model)
    tok.padding_side="left"
    base=AutoModelForCausalLM.from_pretrained(model,dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation="sdpa")
    base.eval()
    cases=read(DATA/"dev.json")
    inputs=[prompt(c) for c in cases]
    rendered=[chat.prompt(h) for h,_ in inputs]
    ids=[tok.encode(c,add_special_tokens=False)[0] for c in LETTERS[:9]]
    targets=torch.tensor([k for _,k in inputs],device="cuda:0")
    models=[("raw",0,0,None)]
    for s in SEEDS:
        for w in (1,2,3):
            name=f"s{s}-on-r{w}"
            adapter=Path(read(CHECKPOINT/(name+".json"))["adapter"])
            for step in (6,12,18,24):
                models.append(("on",s,(w-1)*24+step,adapter if step==24 else adapter/f"checkpoint-{step}"))
        for a in ("static","verified"):
            models.append((a,s,72,Path(read(CHECKPOINT/f"s{s}-{a}-r3.json")["adapter"])))
    summary=[]
    with torch.inference_mode():
        for arm,seed,step,adapter in models:
            dst=OUT/"confidence"/f"{arm}-{seed}-{step}.json"
            if dst.exists():
                rows=read(dst)
            else:
                net=PeftModel.from_pretrained(base,str(adapter)).eval() if adapter else base
                rows=[]
                for i in range(0,len(inputs),8):
                    x=tok(rendered[i:i+8],padding=True,return_tensors="pt",add_special_tokens=False).to("cuda:0")
                    z=net(**x,logits_to_keep=1).logits[:,-1,ids].float()
                    logp=z.log_softmax(-1)
                    y=targets[i:i+len(z)]
                    nll=-logp.gather(1,y[:,None]).flatten()
                    brier=(logp.exp()-torch.nn.functional.one_hot(y,9)) .square().sum(-1)
                    for j,(l,b,correct) in enumerate(zip(nll.tolist(),brier.tolist(),(z.argmax(-1)==y).tolist())):
                        rows.append(dict(id=cases[i+j]["id"],family=cases[i+j]["family"],nll=l,brier=b,correct=correct))
                immutable(dst,rows)
                if adapter: base=net.unload().eval()
            if [r["id"] for r in rows]!=[c["id"] for c in cases]: raise ValueError("Invalid development assignment")
            summary.append(dict(arm=arm,seed=seed,steps=step,cases=len(rows),activities=len({r["family"] for r in rows}),
                                nll=mean(r["nll"] for r in rows),brier=mean(r["brier"] for r in rows),
                                accuracy=mean(r["correct"] for r in rows)))
    write_csv("confidence.csv",summary)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("register","run"))
    p.add_argument("--gpu",type=int,choices=range(8),default=0)
    args=p.parse_args()
    register()
    if args.stage=="run": main(args.gpu)
