"""Audit individual scores, then compute family-weighted estimates and paired contrasts."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .ablation import ABLATIONS, BASE, BASE_CK, BASE_DATA, SCRIPT, adapter
from .report import ci_estimate, csv_write
from .study import CHECKPOINT, DATA, OUT, read, filehash, save


def measured(rows, case_map):
    records = {e["id"]: e for e in rows}
    if records.keys()!=case_map.keys() or len(rows)!=len(records):
        raise ValueError("Unexpected or duplicate test assignment")
    for ident,e in records.items():
        case=case_map[ident]
        if e["family"]!=case["family"] or e["history"][0]["content"]!=case["opening"]:
            raise ValueError("Opening mismatch")
        if e["score"] is None:
            if not e.get("error"):
                raise ValueError("Unexplained missing score")
            continue
        h=e["history"]
        if len(h)!=6 or case["goal"] not in h[-2]["content"]:
            raise ValueError("Incomplete interview")
        d=e["dimensions"]
        disclosed=[any(case[k] in m["content"] for m in h if m["role"]=="user")
                   for k in ("action","purpose")]
        if disclosed!=e["flags"] or d[:2]!=[2*int(v) for v in disclosed]:
            raise ValueError("Points do not match the actual public disclosure")
        if len(d)!=5 or any(type(x)!=int or not 0<=x<=2 for x in d) or sum(d)!=e["score"]:
            raise ValueError("Component score mismatch")
        output=e["judge_output"]
        verification=json.loads(output["text"].strip().removeprefix(chr(96)*3+"json").removesuffix(chr(96)*3).strip())
        ratings=list(verification["ratings"])
        if not all(disclosed):
            ratings[0]=min(1,ratings[0])
        if output["finish"]!="stop" or ratings!=d[2:] or not verification["quote"].strip() or verification["quote"] not in h[-1]["content"]:
            raise ValueError("Final score or evidence differs from the raw assessor return")
    return records


def value(e,metric):
    if e["score"] is None:
        return None
    if metric=="total":
        return e["score"]
    return sum(e["dimensions"][:2] if metric=="elicited" else e["dimensions"][2:])


def estimate(cases, xs, ys=None, maximum=10):
    groups,low,high=defaultdict(list),defaultdict(list),defaultdict(list)
    for ident,case in cases.items():
        a,b=xs[ident],ys[ident] if ys is not None else 0
        family=case["family"]
        if a is not None and b is not None:
            groups[family].append(a-b)
        low[family].append((a if a is not None else 0)-(b if b is not None else maximum))
        high[family].append((a if a is not None else maximum)-(b if b is not None else 0))
    mean,lo,hi=ci_estimate(groups)
    def average(g):
        return sum(sum(v)/len(v) for v in g.values())/len(g)
    return dict(mean=mean,lo=lo,hi=hi,n=sum(map(len,groups.values())),assigned=len(cases),
                families=len(groups),lower_bound=average(low),upper_bound=average(high))


def training_audit():
    records=[]
    specifications={"static_collector": BASE_DATA/"selected-static.json",
                    "random_selection": DATA/"random_selection.json","unguided_pool":DATA/"unguided_pool.json",
                    "r2":BASE_DATA/"selected-on-policy.json"}
    for name,path in specifications.items():
        meta = read((BASE_CK if name=="r2" else CHECKPOINT)/(name+".json"))
        if meta["inputs"]["parent"]!=read(BASE_CK/"r1.json")["sha256"] or meta["steps"]!=24:
            raise ValueError("Unexpected parent or step count")
        if meta["inputs"]["inputs"]!=[filehash(path)]:
            raise ValueError("Training input checksum mismatch")
        mask=read(Path(adapter(name)).parent/"mask_audit.json")
        winners=read(path)
        ids=[e["id"] for e in winners]
        if len(ids)!=48 or set(ids)!={c["id"] for c in read(BASE_DATA/"train1.json")}:
            raise ValueError("Wrong training population")
        tokens=sum(m["tokens"] for m in mask if m["selected"])
        if tokens!=3072 or set(ids)!={m["id"] for m in mask if m["selected"]}:
            raise ValueError("Supervision budget mismatch")
        count=Counter(e["mode"] for e in winners)
        records.append(dict(method=name,steps=meta["steps"],tokens_per_epoch=tokens,epochs=4,
                            rows=len(winners),plain=count["plain"],card=count["card"],
                            training_mean=sum(e["score"] for e in winners)/len(winners)))
    def mask_rows(folder, name):
        weights=Path(read(folder/(name+".json"))["adapter"])
        return read(weights.parent/"mask_audit.json")
    if mask_rows(BASE_CK,"r1")+mask_rows(CHECKPOINT,"static_collector")!=mask_rows(BASE_CK,"once"):
        raise ValueError("Staged static and one-shot models did not receive identical supervision masks")
    return records


def summarize():
    means,contrasts,swaps=[],[],[]
    with (BASE/"main-table.csv").open() as f:
        primary={r["method"]:r for r in csv.DictReader(f)}
    for split in ("test","confirm"):
        cases={c["id"]:c for c in read((BASE_DATA if split=="test" else DATA)/(split+".json"))}
        methods={p.stem:measured(read(p),cases) for p in sorted((OUT/split).glob("*.json"))}
        if split=="test":
            for p in (BASE/"test").glob("*.json"):
                methods.setdefault(p.stem,measured(read(p),cases))
        for method,episodes in methods.items():
            for metric,maxval in (("total",10),("elicited",4),("final",6)):
                numbers={i:value(e,metric) for i,e in episodes.items()}
                result=estimate(cases,numbers,maximum=maxval)
                if split=="test" and method in primary and metric=="total":
                    # Preserve the original per-arm bootstrap iteration order in the published main table.
                    r=primary[method]
                    if abs(result["mean"]-float(r["mean"]))>1e-9 or result["n"]!=int(r["scored"]):
                        raise ValueError("Original main-table score did not reproduce")
                    result.update(lo=float(r["ci_low"]),hi=float(r["ci_high"]))
                means.append(dict(split=split,method=method,metric=metric,**result))
        for a,b in [("r2","raw"),("raw_card","raw"),("r2","once"),("r2","script"),
                    ("r3-resample","r2"),("static_collector","once"),*(("r2",n) for n in ABLATIONS)]:
            for metric,maxval in (("total",10),("elicited",4),("final",6)):
                xs={i:value(e,metric) for i,e in methods[a].items()}
                ys={i:value(e,metric) for i,e in methods[b].items()}
                contrasts.append(dict(split=split,a=a,b=b,metric=metric,**estimate(cases,xs,ys,maxval)))
        swap_records=read(OUT/"swaps"/(split+".json"))
        for arm in read(OUT/"protocol.json")["swaps"]:
            matched={e["id"]:e for e in swap_records if e["arm"]==arm}
            if matched.keys()!=cases.keys():
                raise ValueError("Incomplete swap population")
            x={i:e["original_score"] for i,e in matched.items()}
            y={i:e["swapped_score"] for i,e in matched.items()}
            # The two elicitation flags are fixed, hence differences are entirely on the 0–6 final response.
            x_final={i:v-sum(methods[arm][i]["flags"])*2 if v is not None else None for i,v in x.items()}
            y_final={i:v-sum(methods[arm][i]["flags"])*2 if v is not None else None for i,v in y.items()}
            swaps.append(dict(split=split,method=arm,identical=sum(e["original"] is not None and
                              e["original"]==e["swapped"] for e in matched.values()),
                              **estimate(cases,x_final,y_final,6)))
    for name,rows in (("means",means),("contrasts",contrasts),("swaps",swaps),("training",training_audit())):
        csv_write(OUT/(name+".csv"),rows)
    save(OUT/"verified.json",dict(primary_score_rows=len(means),contrasts=len(contrasts),swap_rows=len(swaps),
                                  primary_protocol=filehash(BASE/"protocol.json"),
                                  followup_protocol=filehash(OUT/"protocol.json")))


if __name__=="__main__":
    summarize()
