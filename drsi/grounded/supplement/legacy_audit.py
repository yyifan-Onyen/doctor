"""Re-evaluate the original published models after detecting a vLLM model-runner discrepancy."""
from pathlib import Path
import random
from ...benchmark import cases
from ... import ablation_cases
from ...interview import rollout
from ...study import ROOT,OUT,filehash,read,immutable,save

def audit():
    source_ck=ROOT/"checkpoints/doctor-interview-v1"
    ab=ROOT/"checkpoints/doctor-ablations-v1"
    weights={"raw":None,"r1":source_ck/"r1.json","r2":source_ck/"r2.json","r3-resample":source_ck/"r3-resample.json",
             "static_collector":ab/"static_collector.json","once":source_ck/"once.json",
             "raw_card":None,"r2_card":source_ck/"r2.json","once_card":source_ck/"once.json",
             "r3-feedback":source_ck/"r3-feedback.json","unguided_pool":ab/"unguided_pool.json",
             "random_selection":ab/"random_selection.json"}
    for seed in (1731,9083):
        for arm in ("r2","static_collector"):
            weights[f"seed-{seed}-{arm}"]=ab/f"seed-{seed}-{arm}.json"
    for split,source in (("original",cases("test")),("confirmation",ablation_cases.cases())):
        for name,manifest in weights.items():
            dest=OUT/"legacy-rerun"/split/(name+".json")
            if dest.exists(): continue
            adapter=read(manifest)["adapter"] if manifest else None
            if adapter and filehash(Path(adapter)/"adapter_model.safetensors")!=read(manifest)["sha256"]:
                raise ValueError("Original model fingerprint mismatch")
            jobs=[(c,"card" if name.endswith("_card") else "plain",0) for c in source]
            random.Random(909).shuffle(jobs)
            eps=rollout(jobs,adapter)
            save(dest,eps)
            print("LEGACY PARITY",split,name,len(eps),flush=True)

if __name__=="__main__":
    audit()
