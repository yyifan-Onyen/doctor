"""Copy only the completed study's aggregate results and inspectable synthetic annotation set."""
import csv
import json
import gzip
from collections import defaultdict
from pathlib import Path
import shutil
from statistics import mean
import sys

PAPER=Path(__file__).resolve().parents[1]
REQUIRED=("means.csv","contrasts.csv","by_seed.csv","training.csv","verified_training.csv","legacy.csv",
          "legacy_paired.csv","historical_corrected.csv","historical_pairs.csv","matching.csv","fixed_evidence.csv",
          "confidence.csv","blinded_annotation.csv","format_transfer.csv","verified_dialogue.csv")

def error_budget(folder):
    """Partition the ten possible points into earned, unasked, and misread evidence."""
    with gzip.open(folder/"cases.jsonl.gz","rt") as stream:
        cases={(r["split"],r["case"]["id"]):r["case"] for r in map(json.loads,stream)}
    records=defaultdict(list)
    with gzip.open(folder/"predictions.jsonl.gz","rt") as stream:
        for rec in map(json.loads,stream):
            split=rec["split"]
            method=rec["arm"]
            if "-step" in method: continue
            method=method.split("-",1)[1] if method[1:5].isdigit() and method.startswith("s") else method
            case=cases[split,rec["id"]]
            asked=[2*case["target"]+i in rec["questions"] for i in (0,1)]
            correct=[q and rec["decision"][i]==case["truth"][i] for i,q in enumerate(asked)]
            obtainable=4*sum(asked)+2*all(asked)
            earned=4*sum(correct)+2*all(correct)
            records[split,method,case["family"]].append((earned,10-obtainable,obtainable-earned))
    methods=defaultdict(list)
    for (split,method,family),scores in records.items():
        methods[split,method].append(tuple(map(mean,zip(*scores))))
    with (folder/"error_budget.csv").open("w") as stream:
        out=csv.writer(stream)
        out.writerow(("split","arm","activities","earned","unasked","misread"))
        for (split,method),activities in sorted(methods.items()):
            parts=list(map(mean,zip(*activities)))
            if abs(sum(parts)-10)>1e-9: raise ValueError("Point partition failed")
            out.writerow((split,method,len(activities),*parts))

def collection_summary(run,folder):
    """Summarize candidate quality and the headroom left for selection in each real pool."""
    with (folder/"collection.csv").open("w") as stream:
        out=csv.writer(stream)
        out.writerow(("pool","cases","mean_candidate_decision","mean_selected_decision",
                      "selected_fully_correct_pct","all_paths_tied_pct","mean_selected_english_proxy"))
        for pool in sorted((run/"collection").iterdir()):
            stats=[]
            for chunk in sorted(pool.glob("[0-9]*.json")):
                data=json.loads(chunk.read_text())
                for paths,selected in zip(zip(*data["paths"],strict=True),data["selected"],strict=True):
                    scores=[row["decision_score"] for row in paths]
                    best=selected["decision_score"]
                    if best!=max(scores): raise ValueError(f"Inconsistent path selection in {pool.name}")
                    stats.append((mean(scores),best,100*(best==10),100*(min(scores)==best),selected["prose_score"]))
            if len(stats)!=1536: raise ValueError(f"Incomplete candidate pool {pool.name}")
            out.writerow((pool.name,len(stats),*map(mean,zip(*stats))))


def main(run):
    result=run/"results"
    missing=[name for name in REQUIRED if not (result/name).is_file()]
    if missing: raise ValueError(f"Study still missing {missing}")
    with (result/"training.csv").open() as f:
        trained=list(csv.DictReader(f))
    if len(trained)!=15 or not all((r["batch"],r["steps"],r["trajectories"])==("256","24","1536") for r in trained):
        raise ValueError("Incomplete core SFT audits")
    with (result/"verified_training.csv").open() as f:
        variants=list(csv.DictReader(f))
    if len(variants)!=6: raise ValueError("Missing paired intervention audits")
    dest=PAPER/"results"/"grounded"
    dest.mkdir(parents=True,exist_ok=True)
    for name in REQUIRED:
        shutil.copy2(result/name,dest/name)
    for name in ("protocol.json","supplement-protocol.json","decision-training-protocol.json","matching-protocol.json",
                 "oracle-protocol.json","confidence-protocol.json","format-protocol.json","verified-dialogue-protocol.json",
                 "benchmark-audit.json","reader-controls-evaluation.json",
                 "reader-status.json","backend-amendment.json","runtime-verified.json","serving-implementation.json"):
        shutil.copy2(run/name,dest/name)
    proof=json.loads((run/"production-parity.json").read_text())
    (dest/"serving-parity.json").write_text(json.dumps({k:v for k,v in proof.items() if k!="rows"},indent=2)+"\n")
    shutil.copy2(PAPER.parents[2]/"drsi/grounded/supplement/rules.md",dest/"annotation.md")
    # Export only this synthetic protocol. The private demonstration corpus is unrelated.
    datadir=run.parents[1]/"data"/run.name
    with gzip.open(dest/"cases.jsonl.gz","wt",encoding="utf-8") as out:
        for split in ("dev","test","stress"):
            for case in json.loads((datadir/(split+".json")).read_text()):
                out.write(json.dumps(dict(split=split,case=case),ensure_ascii=False)+"\n")
    with gzip.open(dest/"predictions.jsonl.gz","wt",encoding="utf-8") as out:
        for split in ("dev","test","stress"):
            for path in sorted((run/split).glob("*.json")):
                for r in json.loads(path.read_text()):
                    fields={k:r[k] for k in ("id","questions","decision","reply","meaning","valid","finish","evidence")}
                    out.write(json.dumps(dict(split=split,arm=path.stem,**fields),ensure_ascii=False)+"\n")
    error_budget(dest)
    collection_summary(run,dest)


if __name__=="__main__":
    main(Path(sys.argv[1]))
