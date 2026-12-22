"""Check unrestricted English transfer for the verified-decision third round."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import random
from statistics import mean

from ... import ablation_cases
from ...benchmark import cases, digest
from ...interview import rollout
from ...launch import workers
from ..results import estimate, write_csv
from ..study import CHECKPOINT, OUT, SEEDS, filehash, immutable, read, save
from .legacy_results import vector


def register():
    immutable(OUT/"verified-dialogue-protocol.json",dict(
        parent=filehash(OUT/"decision-training-protocol.json"),source=filehash(Path(__file__)),
        timing="After observing early verified R3 development results, before any formal test generation.",
        assignment="Original 48 and confirmatory 24 legacy unrestricted English question-and-answer interviews. Same legacy runtime, base and judged endpoints as the other transfer arms.",
        contrast="Verified vs ordinary R3, and verified vs raw, across common scored cases for all three seeds in each comparison. Report total, elicitation and response." ))


def run():
    result=[]
    for split,source in (("original",cases("test")),("confirmation",ablation_cases.cases())):
        directory=OUT/"legacy"/split
        for s in SEEDS:
            name=f"s{s}-verified-r3"
            adapter=read(CHECKPOINT/(name+".json"))["adapter"]
            immutable(OUT/"legacy-inputs"/split/(name+".json"),dict(protocol=filehash(OUT/"verified-dialogue-protocol.json"),
                      model=filehash(Path(adapter)/"adapter_model.safetensors"),cases=digest(source)))
            path=directory/(name+".json")
            if not path.exists():
                jobs=[(c,"plain",0) for c in source]
                random.Random(909).shuffle(jobs)
                save(path,rollout(jobs,adapter))
        def get(name):
            rows=read(directory/(name+".json"))
            ids=[e["id"] for e in rows]
            if len(set(ids))!=len(source) or set(ids)!={c["id"] for c in source}: raise ValueError("Incomplete legacy assignment")
            return {e["id"]:e for e in rows}
        improved=[get(f"s{s}-verified-r3") for s in SEEDS]
        for reference,group in (("raw",[get("raw")]),("on-r3",[get(f"s{s}-on-r3") for s in SEEDS])):
            common=[c for c in source if all(model[c["id"]]["score"] is not None for model in improved+group)]
            for metric in ("total","elicitation","response"):
                by_family=defaultdict(list)
                for c in common:
                    key=c["id"]
                    delta=mean(vector(x[key])[metric] for x in improved)-mean(vector(x[key])[metric] for x in group)
                    by_family[c["family"]].append(delta)
                result.append(dict(split=split,arm="verified-r3",reference=reference,metric=metric,
                                   assigned=len(source),common=len(common),activities=len(by_family),
                                   **estimate(mean(v) for _,v in sorted(by_family.items()))))
    write_csv("verified_dialogue.csv",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("register","run"))
    args=parser.parse_args()
    register()
    if args.stage=="run":
        os.environ.pop("DRSI_WORKER_MODULE",None)
        with workers(): run()
