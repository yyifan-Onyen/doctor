"""Compute full-denominator, paired, activity-weighted estimates from frozen generations."""
from collections import defaultdict
import csv
from functools import lru_cache
from pathlib import Path
import random
from statistics import mean
from .benchmark import score, seed
from .study import CHECKPOINT, DATA, OUT, SEEDS, filehash, read, save

DEST = OUT / "results"


def write_csv(name, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No output rows for {name}")
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(None)
def bootstrap_indices(n):
    rng = random.Random(20261130 + n)
    return [rng.choices(range(n), k=n) for _ in range(5000)]


def estimate(values):
    values = list(values)
    draws = sorted(sum(values[i] for i in ix) / len(ix) for ix in bootstrap_indices(len(values)))
    return dict(mean=mean(values), lo=draws[124], hi=draws[4874])


def by_family(source, episodes, alternate=None):
    truth = {c["id"]: c for c in source}
    by_id = {e["id"]: e for e in episodes}
    if set(by_id) != set(truth) or len(by_id) != len(episodes):
        raise ValueError("Evaluation assignment changed")
    twin = defaultdict(list)
    fam = defaultdict(lambda: defaultdict(list))
    for c in source:
        twin[c["pair"]].append(c)
    for pair in twin.values():
        if len(pair) != 2:
            raise ValueError("Incomplete twin assignment")
        scores, decisions = [], []
        for c, other in (pair,pair[::-1]):
            e, opposite = by_id[c["id"]], by_id[other["id"]]
            m = alternate[c["id"]] if alternate else e["meaning"]
            swapped = alternate[other["id"]] if alternate else opposite["meaning"]
            value = score(c,e["questions"],m) if e["valid"] else 0
            if not alternate and value != e["prose_score"]:
                raise ValueError("Stored prose score disagrees with public questions and decoded outcome")
            exact = score(c,e["questions"],e["decision"])
            if exact != e["decision_score"]:
                raise ValueError("Stored structured-form score is inconsistent")
            cross = score(c,e["questions"],swapped) if opposite["valid"] else 0
            asked = [2*c["target"]+k in e["questions"] for k in (0,1)]
            stats = fam[c["family"]]
            items = dict(prose=value, structured=exact, swapped=cross, swap_gap=value-cross,
                         all_evidence=100*all(asked), complete=100*e["valid"],
                         decodable=100*(min(m)>=0), purpose=100*(e["valid"] and asked[0] and m[0]==c["truth"][0]),
                         subsequent=100*(e["valid"] and asked[1] and m[1]==c["truth"][1]))
            if alternate:
                items["reader_agreement"]=100*(m==e["meaning"])
            for k,v in items.items():
                stats[k].append(v)
            scores.append(value)
            decisions.append(exact)
        stats["twins"].append(100*all(v==10 for v in scores))
        stats["structured_twins"].append(100*all(v==10 for v in decisions))
    return {f:{k:mean(v) for k,v in ms.items()} for f,ms in sorted(fam.items())}


def collapse(group):
    reference = group[0]
    if any(list(arm)!=list(reference) for arm in group):
        raise ValueError("Mismatched activities")
    return {family:{k:mean(arm[family][k] for arm in group) for k in ms} for family,ms in reference.items()}


def metrics(tag, table):
    return [dict(**tag,metric=k,**estimate(ms[k] for ms in table.values())) for k in next(iter(table.values()))]


def summarize_split(split, alternate=False):
    source = read(DATA/(("test" if alternate else split)+".json"))
    directory = OUT/("test" if alternate else split)
    paths = (OUT/"alternate" if alternate else directory).glob("*.json")
    methods = {}
    for path in sorted(paths):
        other={r["id"]:r["meaning"] for r in read(path)} if alternate else None
        methods[path.stem] = by_family(source,read(directory/path.name),other)
    groups = {k:v for k,v in methods.items() if not k.startswith("s") or k=="static"}
    keys={k.split("-",1)[1] for k in methods if k.startswith("s") and k[1:5].isdigit()}
    for k in sorted(keys):
        groups[k]=collapse([methods[f"s{s}-{k}"] for s in SEEDS])
    aggregate=[]
    individual=[]
    for k,v in groups.items():
        aggregate.extend(metrics(dict(split=split,arm=k,n=len(source),families=len(v)),v))
    for k,v in methods.items():
        for metric in ("prose","structured","twins","structured_twins","swap_gap"):
            individual.append(dict(split=split,arm=k,metric=metric,mean=mean(m[metric] for m in v.values())))
    paired=[]
    for a,b in (("on-r3","raw"),("on-r3","on-r1"),("on-r3","on-r2"),("on-r3","static-r3"),
                ("on-r2","static-r2"),("on-r1","raw"),("on-r3","prompt"),("oracle","raw"),
                ("verified-r3","on-r3"),("verified-r3","raw"),("verified-r3","static-r3")):
        if a not in groups or b not in groups:
            continue
        delta={f:{k:v-groups[b][f][k] for k,v in d.items()} for f,d in groups[a].items()}
        paired.extend(metrics(dict(split=split,a=a,b=b,n=len(source),families=len(delta)),delta))
    return aggregate,paired,individual


def audit_training():
    rows=[]
    for rep in SEEDS:
        for w in range(3):
            for arm in (("on",) if w==0 else ("on","static")):
                name=f"s{rep}-{arm}-r{w+1}"
                rec=read(CHECKPOINT/(name+".json"))
                path=Path(rec["adapter"])
                study=read(path/"trainer_state.json")
                log=(path.parent/"train.log").read_text()
                for proof in ("Num examples = 1,536","Total train batch size (w. parallel, distributed & accumulation) = 256",
                              "Gradient Accumulation steps = 16","Total optimization steps = 24"):
                    if proof not in log: raise ValueError(name+" missing "+proof)
                if study["global_step"]!=24 or filehash(path/"adapter_model.safetensors")!=rec["sha256"]:
                    raise ValueError(name+" checkpoint mismatch")
                key=f"s{rep}-w{w}-"+(arm if w else "shared")
                data=DATA/(key+".json")
                selected=read(data)
                if len(selected)!=1536 or len({r["id"] for r in selected})!=1536 or filehash(data)!=rec["inputs"]["data"]:
                    raise ValueError(name+" training data mismatch")
                stats=rec["audit"]
                chunks=sorted((OUT/"collection"/key).glob("[0-9]*.json"))
                path_count=0
                draft_count=0
                for part in chunks:
                    obj=read(part)
                    path_count+=sum(len(p) for p in obj["paths"])
                    draft_count+=sum(len(d) for d in obj["drafts"])
                    for e,paths,drafts in zip(obj["selected"],zip(*obj["paths"]),zip(*obj["drafts"]),strict=True):
                        winner=max(paths,key=lambda r:r["decision_score"])
                        best=max(drafts,key=lambda r:(r["valid"],r["prose_score"]))
                        if e!={**winner,**best}: raise ValueError("Candidate selection differs from frozen rule")
                if (path_count,draft_count)!=(4608,3072): raise ValueError("Unequal rollout budget")
                rows.append(dict(seed=rep,arm=arm,round=w+1,trajectories=len(selected),candidate_paths=path_count,
                                 candidate_replies=draft_count,microbatch=16,accumulation=16,batch=256,epochs=4,
                                 steps=study["global_step"],supervised_tokens_per_epoch=stats["tokens"],
                                 complete_replies=stats["complete_prose"],weight_sha256=rec["sha256"]))
    return rows


def legacy_results():
    summaries=[]
    contrasts=[]
    for split in ("original","confirmation"):
        directory=OUT/"legacy"/split
        episodes={p.stem:{e["id"]:e for e in read(p)} for p in directory.glob("*.json")}
        for method,es in episodes.items():
            assigned=len(es)
            scored=[e for e in es.values() if e["score"] is not None]
            for field in ("total","elicitation","response"):
                def value(e):
                    if field=="total": return e["score"]
                    return sum(e["dimensions"][:2] if field=="elicitation" else e["dimensions"][2:])
                fam=defaultdict(list)
                for e in scored: fam[e["family"]].append(value(e))
                summaries.append(dict(split=split,arm=method,metric=field,assigned=assigned,scored=len(scored),
                                      mean=mean(mean(v) for v in fam.values()) if fam else None))
        for arm in ("on","static"):
            reps=[episodes[f"s{s}-{arm}-r3"] for s in SEEDS]
            base=episodes["raw"]
            for field in ("total","elicitation","response"):
                common=[cid for cid in base if all(es[cid]["score"] is not None for es in reps+[base])]
                groups=defaultdict(list)
                for cid in common:
                    def v(e):
                        if field=="total": return e["score"]
                        return sum(e["dimensions"][:2] if field=="elicitation" else e["dimensions"][2:])
                    groups[base[cid]["family"]].append(mean(v(es[cid]) for es in reps)-v(base[cid]))
                contrasts.append(dict(split=split,arm=arm,metric=field,assigned=len(base),common=len(common),
                                      families=len(groups),**estimate(mean(v) for v in groups.values())))
    write_csv("legacy.csv",summaries)
    write_csv("legacy_paired.csv",contrasts)


def annotation_pack():
    cases=read(DATA/"test.json")
    groups=defaultdict(list)
    for c in cases: groups[c["family"]].append(c)
    rows=[]
    key=[]
    for i,(family,cs) in enumerate(sorted(groups.items())):
        rng=random.Random(seed("annotation",family))
        chosen=rng.sample(cs,3)
        for j,arm in enumerate(("raw","on","static")):
            name="raw" if arm=="raw" else f"s{SEEDS[(i+j)%3]}-{arm}-r3"
            es={e["id"]:e for e in read(OUT/"test"/(name+".json"))}
            c=chosen[j]
            e=es[c["id"]]
            item=f"item-{seed('blind',family,arm):08x}"
            public=[c["opening"]]
            for q in e["questions"]: public.extend([c["questions"][q],c["answers"][q]])
            rows.append(dict(item=item,focus=c["focus"],public_interview="\n".join(public),reply=e["reply"],
                             initial_reason="",subsequent_behavior="",comment=""))
            key.append(dict(item=item,arm=name,case=c["id"],source=item))
    for j in range(6):
        r=rows[j*11]
        item=f"item-{seed('duplicate',r['item']):08x}"
        rows.append(dict(r,item=item))
        key.append(dict(key[j*11],item=item,source=r["item"]))
    random.Random(8013).shuffle(rows)
    write_csv("blinded_annotation.csv",rows)
    save(OUT/"annotation-key.json",key)


def main():
    totals,pairs,seeds=[],[],[]
    for split in ("dev","test","stress","alternate"):
        agg,contrast,per_run=summarize_split(split,split=="alternate")
        totals+=agg
        pairs+=contrast
        seeds+=per_run
    for filename,rows in (("means.csv",totals),("contrasts.csv",pairs),("by_seed.csv",seeds),("training.csv",audit_training())):
        write_csv(filename,rows)
    legacy_results()
    annotation_pack()


if __name__=="__main__":
    main()
