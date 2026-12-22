"""Audit the comparison's shared rollouts, exact target replacements, and actual update budgets."""
from ..results import write_csv
from ..study import OUT,DATA,CHECKPOINT,SEEDS,read,filehash
from .verified import dataset
from pathlib import Path


def main():
    rows=[]
    for s in SEEDS:
        original=read(CHECKPOINT/f"s{s}-on-r3.json")
        verified=read(CHECKPOINT/f"s{s}-verified-r3.json")
        if original["inputs"]["parent"]!=verified["inputs"]["parent"]:
            raise ValueError("Mismatched parents or optimizer steps")
        if not all(r["steps"]==24 for r in (verified,original)):
            raise ValueError("Unexpected optimizer step count")
        dest=dataset(s)
        if filehash(dest)!=verified["inputs"]["data"]: raise ValueError("Dataset hash mismatch")
        rec=read(OUT/"verified-training"/f"{s}.json")
        orig_rows=read(DATA/f"s{s}-w2-on.json")
        new_rows=read(dest)
        replaced=0
        for a,b in zip(orig_rows,new_rows,strict=True):
            if a["id"]!=b["id"] or a["questions"]!=b["questions"] or a["history"][:-1]!=b["history"][:-1]:
                raise ValueError("The two-question path changed")
            if b["target_type"]=="verified_decision":
                if not b["history"][-1]["content"].startswith(a["history"][-1]["content"]+"\n"):
                    raise ValueError("Changed patient utterance")
                replaced+=1
            elif b["reply"]!=a["reply"] or b["history"]!=a["history"]:
                raise ValueError("Unselected natural-language target changed")
        if replaced!=rec["decision_rows"]: raise ValueError("Target audit mismatch")
        for name,ck in (("on",original),("verified",verified)):
            p=Path(ck["adapter"])
            if filehash(p/"adapter_model.safetensors")!=ck["sha256"]:
                raise ValueError("Incorrect final weights")
            rows.append(dict(seed=s,arm=name,shared_R2_sha256=ck["inputs"]["parent"],
                             shared_rollout_sha256=rec["source"],steps=ck["steps"],total_batch=256,
                             rows=len(orig_rows),eligible_pairs=rec["eligible_pairs"],decision_targets=replaced if name=="verified" else 0,
                             supervised_tokens_per_epoch=ck["audit"]["tokens"],adapter_sha256=ck["sha256"]))
    write_csv("verified_training.csv",rows)


if __name__=="__main__":
    main()
