"""Audit the exported main table on CPU using only Python's standard library."""
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

DATA=Path(__file__).resolve().parents[1]/"results"/"grounded"
SEEDS=(6221,1731,9083)


def rows(path):
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify():
    protocol=json.loads((DATA/"protocol.json").read_text())
    second_wording=json.loads((DATA/"supplement-protocol.json").read_text())
    expected={"dev":protocol["splits"]["dev"],"test":protocol["splits"]["test"],
              "stress":second_wording["stress_cases"]}
    lists=defaultdict(list)
    for r in rows(DATA/"cases.jsonl.gz"):
        lists[r["split"]].append(r["case"])
    if set(lists)!=set(expected): raise ValueError("Unexpected evaluation splits")
    for split,cases_ in lists.items():
        payload=json.dumps(cases_,sort_keys=True,ensure_ascii=False).encode()
        if hashlib.sha256(payload).hexdigest()!=expected[split]: raise ValueError(f"Frozen cases differ on {split}")
    cases={(s,c["id"]):c for s,cs in lists.items() for c in cs}
    groups=defaultdict(dict)
    for rec in rows(DATA/"predictions.jsonl.gz"):
        split,arm,ident=rec["split"],rec["arm"],rec["id"]
        c=cases[split,ident]
        query=rec["questions"]
        correct=[int(2*c["target"]+i in query and rec["decision"][i]==c["truth"][i]) for i in range(2)]
        prose=[int(rec["valid"] and 2*c["target"]+i in query and rec["meaning"][i]==c["truth"][i]) for i in range(2)]
        def points(v): return 4*sum(v)+2*all(v)
        if ident in groups[split,arm]: raise ValueError("Repeated prediction")
        groups[split,arm][ident]=(c["family"],c["pair"],points(correct),points(prose))
    summaries={}
    for (split,arm),items in groups.items():
        if set(items)!={ident for s,ident in cases if s==split}: raise ValueError("Incomplete method coverage")
        fam=defaultdict(lambda:defaultdict(list))
        for family,pair,a,b in items.values():
            fam[family][pair].append((a,b))
        stats={}
        for family,pairs in sorted(fam.items()):
            if any(len(v)!=2 for v in pairs.values()): raise ValueError("Incomplete pair")
            stats[family]={}
            for i,(scalar,twin) in enumerate((("structured","structured_twins"),("prose","twins"))):
                stats[family][scalar]=mean(c[i] for vs in pairs.values() for c in vs)
                stats[family][twin]=mean(100*all(c[i]==10 for c in vs) for vs in pairs.values())
        summaries[split,arm]=stats
    def activity_means(split,arm,metric):
        arms=[arm] if (split,arm) in summaries else [f"s{s}-{arm}" for s in SEEDS]
        return [mean(summaries[split,a][f][metric] for a in arms) for f in sorted(summaries[split,arms[0]])]
    grids={}
    def interval(v):
        if len(v) not in grids:
            rng=random.Random(20261130+len(v))
            grids[len(v)]=[rng.choices(range(len(v)),k=len(v)) for _ in range(5000)]
        boot=sorted(sum(v[i] for i in row)/len(v) for row in grids[len(v)])
        return mean(v),boot[124],boot[4874]
    checks=0
    for name in ("means","contrasts"):
        with (DATA/(name+".csv")).open() as f:
            for r in csv.DictReader(f):
                if r["split"]=="alternate" or r["metric"] not in {"structured","structured_twins","prose","twins"}: continue
                split,metric=r["split"],r["metric"]
                if name=="means":
                    values=activity_means(split,r["arm"],metric)
                else:
                    a,b=(activity_means(split,r[key],metric) for key in ("a","b"))
                    values=[x-y for x,y in zip(a,b)]
                obs=interval(values)
                if any(abs(u-float(r[k]))>1e-8 for u,k in zip(obs,("mean","lo","hi"))):
                    raise ValueError(f"Mismatch: {name} {r}")
                checks+=1
    print(f"Verified {len(cases)} case assignments, {sum(map(len,groups.values()))} predictions, and {checks} estimates with activity intervals.")


if __name__=="__main__":
    verify()
