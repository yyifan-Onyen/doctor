"""Evaluate transfer with the original unrestricted interview and original 20B judge."""
import os
import random
from pathlib import Path
from ... import ablation_cases
from ...benchmark import cases,digest
from ...interview import rollout
from ...launch import workers
from ...study import OUT,ROOT,read,save,immutable,filehash
from .probe import arms

def main():
    os.environ.pop("DRSI_WORKER_MODULE",None)
    splits={"original":(cases("test"),ROOT/"runs/doctor-interview-v1/test/raw.json"),
            "confirmation":(ablation_cases.cases(),ROOT/"runs/doctor-ablations-v1/confirm/raw.json")}
    with workers():
        for split,(source,raw_file) in splits.items():
            base=read(raw_file)
            if {x["id"] for x in base}!={c["id"] for c in source}:
                raise ValueError("Legacy manifest mismatch")
            fresh=OUT/"legacy"/split/"raw.json"
            if not fresh.exists():
                jobs=[(c,"plain",0) for c in source]
                random.Random(909).shuffle(jobs)
                save(fresh,rollout(jobs,None))
            for name,adapter,_ in arms():
                if not adapter: continue
                dest=OUT/"legacy"/split/(name+".json")
                immutable(OUT/"legacy-inputs"/split/(name+".json"),dict(supplement=filehash(OUT/"supplement-protocol.json"),
                           model=filehash(Path(adapter)/"adapter_model.safetensors"),cases=digest(source)))
                if dest.exists(): continue
                jobs=[(c,"plain",0) for c in source]
                random.Random(909).shuffle(jobs)
                eps=rollout(jobs,adapter)
                save(dest,eps)
                print("UNRESTRICTED",split,name,flush=True)

if __name__=="__main__":
    main()
