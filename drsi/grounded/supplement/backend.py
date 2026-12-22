"""Validate LoRA-serving against an independent PEFT probe before admitting model results."""
import os
import time
from pathlib import Path
from ..benchmark import SYSTEM,form
from ..study import OUT,ROOT,DATA,CHECKPOINT,SEEDS,read,save,freeze,calibrate,fit,evaluation,evaluate,wave_pool
from ...interview import msg,row,rpc
from ...launch import workers


def check():
    pilot=OUT/"backend-diagnostic"
    cases={c["id"]:c for c in read(DATA/"dev.json")}
    refs=OUT/"parity"
    adapters=[("raw",None),("s6221-on-r1-step6",str(Path(read(CHECKPOINT/"s6221-on-r1.json")["adapter"])/"checkpoint-6"))]
    runs={}
    for name,adapter in adapters:
        target=read(refs/(name+".json"))["rows"]
        eps={e["id"]:e for e in read(pilot/"dev"/(name+".json"))}
        found=[]
        for stage in (0,1,2):
            anchors=[r for r in target if r["stage"]==stage]
            batch=[]
            for r in anchors:
                e=eps[r["id"]]
                h=[msg("system",SYSTEM)]+list(e["history"][:2*stage+1])
                if stage==2: h[-1]=msg("user",h[-1]["content"]+"\n"+form(cases[r["id"]]))
                batch.append(row(h,1763))
            out=rpc("doctor",dict(rows=batch,temperature=0,max_tokens=1,alphabet="ABCDEFGHI" if stage==2 else "ABCDE",adapter=adapter))
            found.extend(dict(r,corrected=v["text"]) for r,v in zip(anchors,out,strict=True))
        runs[name]=found
    changed=[(x,y) for x,y in zip(*runs.values()) if x["transformers"]!=y["transformers"]]
    resolved=sum(y["corrected"]==y["transformers"] for x,y in changed)
    agree={k:sum(r["corrected"]==r["transformers"] for r in rows) for k,rows in runs.items()}
    save(OUT/"production-parity.json",dict(agreements=agree,n=144,changed=len(changed),resolved=resolved,rows=runs))
    if min(agree.values())<136 or resolved<.75*len(changed):
        raise RuntimeError("Serving lost too many PEFT decisions; do not collect on-policy data.")
    print("BACKEND VERIFIED",agree,"changed",resolved,len(changed),flush=True)


def main():
    os.environ["VLLM_USE_V2_MODEL_RUNNER"]="0"
    os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
    freeze()
    from .resources import inference,schedule
    with inference() as devices:
        check()
        calibrate()
        schedule(devices)
        for split in ("dev","test"):
            evaluation(split)
            for rep in SEEDS:
                name=f"s{rep}-verified-r3"
                evaluate(split,name,read(CHECKPOINT/(name+".json"))["adapter"])

if __name__=="__main__":
    main()
