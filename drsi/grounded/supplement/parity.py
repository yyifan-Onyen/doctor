"""Compare vLLM menu selections with an independent Transformers/PEFT forward pass."""
import argparse
from pathlib import Path
import os
from ..benchmark import form, SYSTEM, LETTERS, STATES
from ... import chat
from ...interview import msg
from ...study import OUT,DATA,read,save,filehash

def main():
    p=argparse.ArgumentParser()
    p.add_argument("method")
    p.add_argument("--adapter",type=Path)
    p.add_argument("--gpu",type=int,choices=range(8),default=0)
    p.add_argument("--count",type=int,default=48)
    args=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]=str(args.gpu)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    import subprocess
    free=int(subprocess.check_output(["nvidia-smi","-i",str(args.gpu),"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True))
    if free<15000: raise ValueError("Insufficient free memory for parity check")
    model=os.environ["DRSI_QWEN"]
    t=AutoTokenizer.from_pretrained(model)
    t.padding_side="left"
    net=AutoModelForCausalLM.from_pretrained(model,torch_dtype=torch.bfloat16,device_map={"":"cuda:0"},attn_implementation="sdpa")
    if args.adapter: net=PeftModel.from_pretrained(net,str(args.adapter))
    net.eval()
    cases={c["id"]:c for c in read(DATA/"dev.json")}
    episodes=read(OUT/"dev"/(args.method+".json"))
    stride=max(1,len(episodes)//args.count)
    batch=episodes[::stride][:args.count]
    results=[]
    with torch.inference_mode():
        for stage in (0,1,2):
            allowed=LETTERS[:5 if stage!=2 else 9]
            ids=torch.tensor([t.encode(c,add_special_tokens=False)[0] for c in allowed],device="cuda:0")
            for start in range(0,len(batch),8):
                es=batch[start:start+8]
                visible=[]
                expected=[]
                for e in es:
                    c=cases[e["id"]]
                    h=[msg("system",SYSTEM)]+list(e["history"][:2*stage+1])
                    if stage==2:
                        h[-1]=msg("user",h[-1]["content"]+"\n"+form(c))
                        pos=c["forms"].index(STATES.index(tuple(e["decision"])))
                    else: pos=c["menus"][stage].index(e["questions"][stage])
                    visible.append(chat.prompt(h))
                    expected.append(pos)
                inputs=t(visible,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda:0")
                logits=net(**inputs,logits_to_keep=1).logits[:,-1,ids].float()
                for e,j,v in zip(es,expected,logits.cpu().tolist()):
                    top=max(range(len(v)),key=v.__getitem__)
                    results.append(dict(id=e["id"],stage=stage,vllm=allowed[j],transformers=allowed[top],logits=v))
    save(OUT/"parity"/(args.method+".json"),dict(adapter=filehash(args.adapter/"adapter_model.safetensors") if args.adapter else None,rows=results))
    print(args.method,"agreements",sum(r["vllm"]==r["transformers"] for r in results),len(results))

if __name__=="__main__":
    main()
