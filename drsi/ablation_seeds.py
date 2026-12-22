"""Conditional seed sensitivity of the second-update collector contrast."""
import argparse
from collections import defaultdict
from pathlib import Path
import os
import random
import subprocess
import tempfile

from .ablation import BASE_CK, BASE_DATA, adapter
from .ablation_results import estimate, measured
from .launch import workers
from .study import CHECKPOINT, DATA, HERE, OUT, cached_rollout, filehash, immutable, read, save

SEEDS=(1731,9083)
CONDITIONS={"r2":"selected-on-policy.json","static_collector":"selected-static.json"}


def register():
    immutable(OUT/"seed-check"/"protocol.json",dict(seeds=list(SEEDS),parent=read(BASE_CK/"r1.json")["sha256"],
              inputs={k:filehash(BASE_DATA/v) for k,v in CONDITIONS.items()}, source=filehash(Path(__file__)),
              script=filehash(HERE/"train.sh"), arms=list(CONDITIONS),splits=["test","confirm"],
              design="Post-hoc seed sensitivity. Same trained R1, collection pools, selected training histories and masks. Change only the wave-two optimizer/data seed. Report every seed.",
              outcome="Frozen collector minus on-policy collector; pair within task, aggregate activities equally."))


def run_train(condition,seed):
    record=CHECKPOINT/f"seed-{seed}-{condition}.json"
    if record.exists():
        if filehash(Path(read(record)["adapter"])/"adapter_model.safetensors")!=read(record)["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        return
    config=OUT/"seed-check"/str(seed)
    config.mkdir(parents=True,exist_ok=True)
    original=(HERE/"train.sh").read_text()
    fixed="--seed 6221 --data_seed 6221"
    if original.count(fixed)!=1:
        raise ValueError("Training seed specification no longer matches")
    script=config/"train.sh"
    # Reuse the frozen command byte-for-byte except for the two seed arguments.
    for path,contents in ((script,original.replace(fixed,f"--seed {seed} --data_seed {seed}")),
                          (config/"env.sh",(HERE/"env.sh").read_text())):
        if path.exists() and path.read_text()!=contents:
            raise ValueError("Seed training command changed")
        if not path.exists():
            path.write_text(contents)
    folder=Path(tempfile.mkdtemp(prefix=f"seed-{seed}-{condition}-",dir=CHECKPOINT))
    with (folder/"train.log").open("w") as log:
        subprocess.run(["bash",str(script),str(folder),adapter("r1"),"3072",str(BASE_DATA/CONDITIONS[condition])],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    weight=folder/"adapter"
    if (read(folder/"mask_audit.json")!=read(Path(adapter(condition)).parent/"mask_audit.json")
        or read(weight/"trainer_state.json")["global_step"]!=24):
        raise ValueError("Changed supervision masks or update count")
    save(record,dict(seed=seed,condition=condition,adapter=str(weight),steps=24,sha256=filehash(weight/"adapter_model.safetensors"),
                     parent=read(BASE_CK/"r1.json")["sha256"],script=filehash(script)))


def run_eval():
    with workers():
        for split in ("test","confirm"):
            cases=read((BASE_DATA if split=="test" else DATA)/(split+".json"))
            random.Random(909).shuffle(cases)
            for seed in SEEDS:
                for cond in CONDITIONS:
                    record=read(CHECKPOINT/f"seed-{seed}-{cond}.json")
                    if filehash(Path(record["adapter"])/"adapter_model.safetensors")!=record["sha256"]:
                        raise ValueError("Seed weight checksum mismatch")
                    jobs=[(c,"plain",0) for c in cases]
                    rows=cached_rollout(f"seed-{seed}-{cond}-{split}",jobs,record["adapter"])
                    immutable(OUT/"seed-check"/split/f"{seed}-{cond}.json",rows)


def summarize():
    out={}
    for split in ("test","confirm"):
        cs={c["id"]:c for c in read((BASE_DATA if split=="test" else DATA)/(split+".json"))}
        estimates={}
        seed_differences={}
        for seed in (6221,*SEEDS):
            scored={}
            for cond in CONDITIONS:
                path=OUT/split/f"{cond}.json" if seed==6221 else OUT/"seed-check"/split/f"{seed}-{cond}.json"
                scored[cond]={i:e["score"] for i,e in measured(read(path),cs).items()}
            estimates[str(seed)]=estimate(cs,scored["static_collector"],scored["r2"])
            seed_differences[seed]={i:(scored["static_collector"][i]-scored["r2"][i]) if
                                    None not in (scored["static_collector"][i],scored["r2"][i]) else None for i in cs}
        # First average seed contrasts on tasks scored in every arm/seed. Bootstrap activities only.
        common={i:sum(seed_differences[s][i] for s in seed_differences)/3 if
                all(seed_differences[s][i] is not None for s in seed_differences) else None for i in cs}
        d=estimate(cs,common)
        estimates["common_three_seed_mean"]={k:v for k,v in d.items() if k not in {"lower_bound","upper_bound"}}
        out[split]=estimates
    save(OUT/"seed-check"/"summary.json",out)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["register","train","eval","summary"])
    cli.add_argument("--seed",type=int,choices=SEEDS)
    args=cli.parse_args()
    register()
    if args.stage=="train":
        if args.seed is None:
            cli.error("--seed required for training")
        for key in CONDITIONS:
            run_train(key,args.seed)
    if args.stage=="eval":
        run_eval()
    if args.stage in ("eval","summary"):
        summarize()
