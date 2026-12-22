"""Select a plain-input RSI checkpoint on development activities only."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .study import CHECKPOINT, HERE, OUT, filehash, immutable, read


OPTIONS = ["r1","r2","r3-feedback","r3-resample"]


def register():
    immutable(OUT/"selection-protocol.json",dict(source=filehash(HERE/"select.py"),models=OPTIONS,
              metric="Mean over four dev activity families, assigning zero to missing scores for selection only.",
              ties="Earlier round first; feedback before unguided resampling in round three.",
              role="Operational selection within ordinary-input RSI runs. The frozen primary comparison remains R2."))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--register",action="store_true")
    args=parser.parse_args()
    register()
    if args.register:
        return
    scores={}
    for arm in OPTIONS:
        families=defaultdict(list)
        for e in read(OUT/"dev"/(arm+".json")):
            families[e["family"]].append(e["score"] or 0)
        if len(families)!=4 or any(len(x)!=4 for x in families.values()):
            raise ValueError("Incomplete development activity denominator")
        scores[arm]=mean(map(mean,families.values()))
    choice=max(OPTIONS,key=scores.__getitem__)
    meta=read(CHECKPOINT/(choice+".json"))
    if filehash(Path(meta["adapter"])/"adapter_model.safetensors")!=meta["sha256"]:
        raise ValueError("Changed selected checkpoint")
    immutable(OUT/"selected.json",dict(model=choice,dev=scores,adapter=meta["adapter"],sha256=meta["sha256"]))


if __name__=="__main__":
    main()
