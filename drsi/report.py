"""Case-family means and paired uncertainty from the complete assigned manifest."""
import csv
from collections import Counter, defaultdict
import random
from statistics import mean

from .benchmark import digest
from .study import ARMS, CHECKPOINT, DATA, OUT, read, save, filehash


def ci_estimate(family_values):
    means = [mean(v) for v in family_values.values() if v]
    if not means:
        return (None, None, None)
    rng = random.Random(94181)
    boots = sorted(mean(rng.choices(means, k=len(means))) for _ in range(5000))
    return (mean(means), boots[124], boots[4874])


def csv_write(path, rows):
    with path.open("w", newline="") as output:
        w = csv.DictWriter(output, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verification():
    protocol = read(OUT/"protocol.json")
    for k, expected in protocol["manifests"].items():
        if digest(read(DATA/(k+".json"))) != expected:
            raise ValueError("Changed case manifest")
    train_scenes = {c["family"] for c in read(DATA/"train0.json")}
    for phase, predecessor in (("r1",None), ("r2","r1"), ("once",None)):
        meta = read(CHECKPOINT/(phase+".json"))
        from pathlib import Path
        adapter = Path(meta["adapter"])
        audits = read(adapter.parent/"mask_audit.json")
        expected = 6144 if phase=="once" else 3072
        if sum(r["tokens"] for r in audits if r["selected"]) != expected:
            raise ValueError("Unexpected loss mask budget")
        if filehash(adapter/"adapter_model.safetensors") != meta["sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        parent_hash = read(CHECKPOINT/(predecessor+".json"))["sha256"] if predecessor else None
        if meta["inputs"]["parent"] != parent_hash:
            raise ValueError("Broken checkpoint chain")
        for item in audits:
            if item["id"].split("-")[0] != "train" or "-".join(item["id"].split("-")[:2]) not in train_scenes:
                raise ValueError("Held-out case present in training")


def summarize(split):
    manifest = {c["id"]:c for c in read(DATA/(split+".json"))}
    rows = []
    arms = {}
    dimensions = []
    for arm in [*ARMS, "raw_20b"]:
        episodes = read(OUT/split/(arm+".json"))
        by_id = {e["id"]:e for e in episodes}
        if len(episodes)!=len(by_id) or by_id.keys()!=manifest.keys():
            raise ValueError("Evaluation does not cover assigned cases")
        arms[arm] = by_id
        values = defaultdict(list)
        dims = [defaultdict(list) for _ in range(5)]
        errors = Counter()
        for ident,e in by_id.items():
            case = manifest[ident]
            if e["family"]!=case["family"] or e["history"][0]["content"]!=case["opening"]:
                raise ValueError("Case linkage mismatch")
            if e["score"] is None:
                errors[e["error"]] += 1
                continue
            d=e["dimensions"]
            if (len(d)!=5 or any(type(i) is not int or i<0 or i>2 for i in d)
                or sum(d)!=e["score"] or len(e["history"])!=6):
                raise ValueError("Invalid score or incomplete transcript")
            values[e["family"]].append(e["score"])
            for i,v in enumerate(d):
                dims[i][e["family"]].append(v)
        est,lo,hi = ci_estimate(values)
        rows.append(dict(method=arm, mean=est, lo=lo, hi=hi, scored=len(episodes)-sum(errors.values()),
                         assigned=len(episodes), families=len(values), errors=dict(errors)))
        dimensions.append(dict(method=arm, **{name:mean(map(mean,g.values())) if g else None
                               for name,g in zip(("action","purpose","grounding","response","collaboration"),dims)}))
    contrasts=[]
    for a,b in (("r2","raw"),("r1","raw"),("r2","r1"),("r2","once"),("raw_card","raw"),
                ("r2_card","raw_card"),("r2_card","once_card"),("r2_card","r2"),("raw_20b","raw")):
        groups=defaultdict(list)
        bounds=defaultdict(list)
        for k,c in manifest.items():
            x,y=arms[a][k]["score"],arms[b][k]["score"]
            if x is not None and y is not None:
                groups[c["family"]].append(x-y)
            bounds[c["family"]].append(((x if x is not None else 0)-(y if y is not None else 10),
                                        (x if x is not None else 10)-(y if y is not None else 0)))
        est,lo,hi=ci_estimate(groups)
        contrasts.append(dict(a=a,b=b,delta=est,lo=lo,hi=hi,paired=sum(map(len,groups.values())),
                              worst=mean(mean(v[0] for v in g) for g in bounds.values()),
                              best=mean(mean(v[1] for v in g) for g in bounds.values())))
    for key,data in (("main",rows),("paired",contrasts),("dimensions",dimensions)):
        csv_write(OUT/(split+"-"+key+".csv"),data)
    return dict(main=rows,paired=contrasts,dimensions=dimensions)


def main():
    verification()
    data={k:summarize(k) for k in ("dev","test")}
    save(OUT/"summary.json",data)
    for row in data["test"]["main"]:
        print(row)


if __name__ == "__main__":
    main()
