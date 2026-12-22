"""Prospectively frozen iterative self-training and activity-held-out evaluation.

Each round the collector answers fresh training cases until EPISODES fully correct interviews are
found. The student trains once over them (5 updates at batch 256) and, for Doctor RSI, collects the
next round itself. The fixed collector keeps the base model as collector; one-shot SFT trains once
on the fixed collector's pools.
"""
import argparse
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
import os
import subprocess
import tempfile
import random
from .benchmark import manifest, seed
from .quoted import read_evidence
from .rollout import decide, prose, decode
from .settings import BATCH, CHUNK, DRAFTS, EPISODES, FULL, PATHS, STEPS, WAVES
from . import settings
from ..benchmark import digest
from ..launch import workers
from ..study import DATA,CHECKPOINT,OUT,ROOT,filehash,immutable,read,save

HERE=Path(__file__).resolve().parent
SEEDS=tuple(int(s) for s in os.getenv("DRSI_SEEDS","6221,1731,9083").split(","))
ROUNDS=int(os.getenv("DRSI_ROUNDS",settings.ROUNDS))
# Selection ablations (GOAL 4.2b) run only the updated-collector arm:
#   rsi       full method (one plain + two interview-prompt paths, best path kept only at 10/10)
#   plain     all three paths and both drafts use the plain prompt; same full-score gate
#   nofilter  best of three paths kept whatever its score
#   random    one uniformly random path and one random valid draft, no score used
VARIANT=os.getenv("DRSI_VARIANT","rsi")
if VARIANT not in ("rsi","plain","nofilter","random"): raise ValueError("Unknown DRSI_VARIANT")
if ROUNDS<1: raise ValueError("DRSI_ROUNDS must be positive")
BASELINES=[("raw","plain","doctor"),("prompt","card","doctor"),("oracle","oracle","doctor"),
           ("position","position","doctor"),("20b","plain","reader")] if VARIANT=="rsi" else []

def keys():
    """(seed, round, arm). Round 0 is shared; 'once' trains after every fixed-collector pool exists."""
    out=[]
    for rep in SEEDS:
        out.append((rep,0,"on"))
        for r in range(1,ROUNDS):
            out+=[(rep,r,"on")]+([(rep,r,"static")] if VARIANT=="rsi" else [])
        if VARIANT=="rsi":
            out.append((rep,ROUNDS,"once"))
    return out

def model_name(key):
    rep,r,arm=key
    return f"s{rep}-once" if arm=="once" else f"s{rep}-{arm}-r{r+1}"

def pool_name(key):
    rep,r,arm=key
    if arm=="once": return f"s{rep}-once"
    return f"s{rep}-r{r}-shared" if r==0 else f"s{rep}-r{r}-{arm}"

def collector(key):
    """The trained key whose adapter collects this pool; None means the base model."""
    rep,r,arm=key
    return (rep,r-1,"on") if arm=="on" and r>0 else None

def parent(key):
    rep,r,arm=key
    if arm=="once" or r==0: return None
    return (rep,r-1,"on" if r==1 else arm)

def once_sources(rep):
    return [(rep,0,"on")]+[(rep,r,"static") for r in range(1,ROUNDS)]

def model_hashes():
    return {k:{f.name:filehash(f) for f in sorted(Path(os.environ[k]).iterdir()) if f.is_file()}
            for k in ("DRSI_QWEN","DRSI_READER_MODEL")}

def freeze():
    for path in (DATA,OUT,CHECKPOINT):
        path.mkdir(parents=True,exist_ok=True)
    cases={s:manifest(s) for s in ("dev","test")}
    for name,rows in cases.items():
        immutable(DATA/f"{name}.json",rows)
    sources={name:filehash(HERE/name) for name in ("benchmark.py","reader.py","rollout.py","data.py","worker.py","train.sh",
                                                   "scenes.tsv","study.py","quoted.py","validation.tsv","settings.py")}
    sources["chat.py"]=filehash(HERE.parent/"chat.py")
    sources=amended(sources)
    reader=Path(os.environ["DRSI_READER_MODEL"]).name
    reader=f"{reader} ({'Harmony reasoning' if reader.startswith('gpt-oss') else 'thinking disabled'})"
    immutable(OUT/"protocol.json",dict(
        sources=sources,splits={k:digest(v) for k,v in cases.items()},seeds=list(SEEDS),rounds=ROUNDS,variant=VARIANT,
        doctor=f"{Path(os.environ['DRSI_QWEN']).name}, thinking disabled; every doctor turn carries an empty thinking block in rollout and SFT.",
        models=model_hashes(),
        primary="Final Doctor RSI round minus raw on the grounded structured decision (0-10). Patient evidence must have been solicited for each correct decision. The procedural twin endpoint requires both opposite variants fully correct.",
        free_text=f"The unchanged history also elicits an independent English reply, without access to the form or choices. Recover its two attributes using the frozen reader {reader} with checked quotations. If fewer than 90% of fresh anchors jointly correct or generic replies earn credit, label all text scores exploratory. Truncated doctor reply scores zero, invalid reader attributes receive no credit.",
        specificity="Both variants must independently recover both elicited attributes (10/10 on each) for twin success. Report both structured and free-text endpoints.",
        comparator="Doctor RSI (updated collector) versus the fixed collector (base model collects every round, student continues) and one-shot SFT on the fixed collector's pools from the base model. The first round is shared within each seed.",
        evaluation="Dev after every round for every trained model. Test, once all training is complete, for every Doctor RSI round, the final fixed-collector round and one-shot SFT.",
        controls=["raw+card","raw with oracle questions","raw always first menu item",f"reader model {reader} as doctor, plain","generic reply","correct/swapped disclosed states"],
        readers=f"Training ranks two drafts with a few-shot direct decoder. Development and test use a separate blind decoder ({reader}) requiring verified quotes; no selection feedback or gold states visible.",
        exact="Same public history with nine shuffled interpretations. Exact structured decision scored independently of prose.",
        acquisition="No standalone credit. Each correct attribute with public target evidence earns 4; both earn 2 extra.",
        data=f"32 training activities, 8 development, 24 test. Round r draws training cases from generator waves {WAVES}r to {WAVES}r+{WAVES-1}, pairs shuffled by digest(('round', r, pair)), and consumes them in order until {EPISODES} fully correct interviews are found. Cases are never reused across rounds. Variants are not independent patients.",
        training=dict(episodes_per_round=EPISODES,question_paths_per_case=PATHS,prose_drafts_per_selected_path=DRAFTS,
                      selection=f"Highest exact-grounded path (ties prefer plain then lower index), kept only if its decision scores {FULL}; highest verified prose on that path, ties prefer plain. Model never sees the hidden key.",
                      supervision="Plain system, two menu actions plus the selected complete English reply. Truncated prose masked; action labels retained.",
                      batch=BATCH,microbatch=4,accumulation=64,world_size=1,epochs=1,steps_per_round=STEPS,
                      rank=16,alpha=32,lr=.0002,schedule="constant"),
        uncertainty="Equal activity weights. Paired activity bootstrap on the mean across the three training seeds. Report individual seeds; intervals conditional on these seeds, not resampled.",
        tuning="No target score or monotonicity rule. Test never enters selection. No clinical outcome inference."))
    print("REGISTERED",OUT,flush=True)

def amended(sources):
    """Map current source hashes back to the frozen ones for changes recorded in OUT/amendments.json."""
    path=OUT/"amendments.json"
    if not path.exists() or not (OUT/"protocol.json").exists():
        return sources
    frozen=read(OUT/"protocol.json")["sources"]
    out=dict(sources)
    for item in read(path):
        for name,change in item["sources"].items():
            if frozen.get(name)==change["old"] and out.get(name)==change["new"]:
                out[name]=change["old"]
    return out

def calibrate():
    import csv
    from .reader import controls
    calibration=controls()
    selection=decode([t for t,_ in calibration],["the printed slip"]*len(calibration))
    immutable(OUT/"reader-controls-selection.json",[dict(reply=t,expected=k,observed=o) for (t,k),o in zip(calibration,selection)])
    with (HERE/"validation.tsv").open() as stream:
        evaluation=[(t,[ord(c)-65 for c in k]) for k,t in csv.reader(stream,delimiter="\t")]
    cited=read_evidence([t for t,_ in evaluation],["the printed slip"]*len(evaluation))
    records=[dict(reply=t,expected=k,observed=[v["code"] for v in pair],evidence=pair)
             for (t,k),pair in zip(evaluation,cited,strict=True)]
    immutable(OUT/"reader-controls-evaluation.json",records)
    hits=sum(r["observed"]==r["expected"] for r in records)
    qualified=hits>=.9*len(records) and all(r["observed"]==[3,3] for r in records if r["expected"]==[3,3])
    immutable(OUT/"reader-status.json",dict(correct=hits,total=len(records),free_text_validated_on_anchors=qualified))
    print("Reader anchor matches evaluation",hits,len(records),"qualified",qualified,flush=True)

def round_cases(r):
    """Fresh training cases for round r, in a fixed order shared by every seed and arm."""
    path=DATA/f"round{r}.json"
    if path.exists(): return read(path)
    pairs=defaultdict(list)
    for w in range(WAVES*r,WAVES*(r+1)):
        for c in manifest("train",w):
            pairs[c["pair"]].append(c)
    order=sorted(pairs,key=lambda p:digest(("round",r,p)))
    rows=[c for p in order for c in pairs[p]]
    immutable(path,rows)
    return rows

def collect(key,adapter):
    rep,r,arm=key
    name=pool_name(key)
    target=DATA/f"{name}.json"
    if arm=="once":
        immutable(target,[e for k in once_sources(rep) for e in read(DATA/f"{pool_name(k)}.json")])
        return target
    source=round_cases(r)
    folder=OUT/"collection"/name
    immutable(folder/"input.json",dict(protocol=filehash(OUT/"protocol.json"),adapter=filehash(Path(adapter)/"adapter_model.safetensors") if adapter else None,
                                      cases=digest(source),rep=rep,round=r))
    selected,used=[],0
    for i in range(0,len(source),CHUNK):
        if len(selected)>=EPISODES: break
        batch=source[i:i+CHUNK]
        chunk=folder/f"{i:05}.json"
        if not chunk.exists():
            card=False if VARIANT=="plain" else None
            paths=[decide(batch,adapter,s,True,rep=rep,card=card) for s in range(PATHS)]
            if VARIANT=="random":
                pick=[random.Random(seed("path",rep,r,c["id"])).randrange(PATHS) for c in batch]
                winners=[group[k] for group,k in zip(zip(*paths),pick)]
            else:
                winners=[max(group,key=lambda e:e["decision_score"]) for group in zip(*paths)]
            full=[(c,e) for c,e in zip(batch,winners) if e["decision_score"]==FULL or VARIANT in ("nofilter","random")]
            drafts,final=[],[]
            if full:
                cases,eps=map(list,zip(*full))
                drafts=[prose(cases,eps,adapter,d,True,rep=rep,card=card) for d in range(DRAFTS)]
                for c,e,ds in zip(cases,eps,zip(*drafts)):
                    if VARIANT=="random":
                        valid=[x for x in ds if x["valid"]] or list(ds)
                        best=valid[random.Random(seed("draft",rep,r,c["id"])).randrange(len(valid))]
                    else:
                        best=max(ds,key=lambda x:(x["valid"],x["prose_score"]))
                    final.append(dict(e,**best))
            save(chunk,dict(paths=paths,drafts=drafts,selected=final))
        selected.extend(read(chunk)["selected"])
        used+=len(batch)
        print("COLLECT",name,used,len(selected),flush=True)
    if len(selected)<EPISODES:
        raise RuntimeError(f"{name}: {len(selected)} fully correct interviews from all {used} cases; reserve more waves per round")
    immutable(folder/"summary.json",dict(cases=used,question_paths=used*PATHS,fully_correct=len(selected),
                                         rate=round(len(selected)/used,4),kept=EPISODES))
    immutable(target,selected[:EPISODES])
    return target

def train(key,pool,parent_adapter,gpu):
    rep,r,arm=key
    name=model_name(key)
    record=CHECKPOINT/f"{name}.json"
    args=dict(protocol=filehash(OUT/"protocol.json"),data=filehash(pool),seed=rep,
              parent=filehash(Path(parent_adapter)/"adapter_model.safetensors") if parent_adapter else None)
    if record.exists():
        existing=read(record)
        if existing["inputs"]!=args or filehash(Path(existing["adapter"])/"adapter_model.safetensors")!=existing["sha256"]:
            raise ValueError("Checkpoint inputs or output changed")
        return existing["adapter"]
    folder=Path(tempfile.mkdtemp(prefix=name+"-",dir=CHECKPOINT))
    print("TRAIN",name,folder,flush=True)
    with (folder/"train.log").open("w") as f:
        subprocess.run(["bash",str(HERE/"train.sh"),str(folder),parent_adapter or "base",str(pool),str(gpu),str(rep)],
                       stdout=f,stderr=subprocess.STDOUT,check=True)
    adapter=folder/"adapter"
    n=read(adapter/"trainer_state.json")["global_step"]
    expected=len(read(pool))//BATCH
    if n!=expected:
        raise RuntimeError(f"{name}: {n} updates, expected {expected}")
    weight=filehash(adapter/"adapter_model.safetensors")
    if weight==args["parent"]: raise RuntimeError("Unchanged adapter")
    save(record,dict(inputs=args,adapter=str(adapter),sha256=weight,steps=n,audit=read(folder/"audit.json")))
    return str(adapter)

def trainer_slots():
    from ..launch import authorized
    slots=[int(g) for g in os.getenv("DRSI_TRAIN_GPUS",os.getenv("DRSI_TRAIN_GPU","2")+","+os.getenv("DRSI_STATIC_GPU","3")).split(",")]
    if not slots or not set(slots)<=authorized():
        raise ValueError("Trainer devices must be within DRSI_GPUS")
    return slots

def fit():
    # Trainer slots: one concurrent training job per listed device (a device may be listed twice).
    gpus=trainer_slots()
    pending=set(keys())
    trained,pools,futures,done_dev={}, {}, {}, set()
    baselines=list(BASELINES)
    # Updated-collector rounds are the critical path, so they go first.
    order=lambda k:(k[2]!="on",k[1],SEEDS.index(k[0]))
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        while pending or futures:
            for job,(key,gpu) in list(futures.items()):
                if job.done():
                    trained[key]=job.result()
                    del futures[job]
            free=[g for g in range(len(gpus)) if all(g!=info[1] for info in futures.values())]
            trainable=sorted((k for k in pending if k in pools and (parent(k) is None or parent(k) in trained)),key=order)
            if trainable and free:
                key=trainable[0]
                futures[pool.submit(train,key,pools[key],trained.get(parent(key)),gpus[free[0]])]=(key,free[0])
                pending.remove(key)
                continue
            collectable=sorted((k for k in pending if k not in pools and
                                (all(s in pools for s in once_sources(k[0])) if k[2]=="once"
                                 else collector(k) is None or collector(k) in trained)),key=order)
            if collectable:
                key=collectable[0]
                pools[key]=collect(key,trained.get(collector(key)))
                continue
            if baselines:
                name,mode,role=baselines.pop(0)
                evaluate("dev",name,mode=mode,role=role)
                continue
            staged=[k for k in trained if k not in done_dev]
            if staged:
                key=staged[0]
                evaluate("dev",model_name(key),trained[key])
                done_dev.add(key)
                continue
            if futures:
                wait(futures,return_when=FIRST_COMPLETED)
            elif pending:
                raise RuntimeError(f"No runnable work for {sorted(pending)}")
    for key in trained:
        if key not in done_dev:
            evaluate("dev",model_name(key),trained[key])

def evaluate(split,name,adapter=None,mode="plain",role="doctor"):
    path=OUT/split/(name+".json")
    source=read(DATA/f"{split}.json")
    metadata=dict(model=role,mode=mode,weights=filehash(Path(adapter)/"adapter_model.safetensors") if adapter else None,
                  cases=digest(source),protocol=filehash(OUT/"protocol.json"))
    immutable(OUT/"eval-inputs"/split/(name+".json"),metadata)
    if path.exists(): return
    rows=[]
    for i in range(0,len(source),128):
        batch=source[i:i+128]
        eps=decide(batch,adapter,role=role,mode=mode)
        replies=prose(batch,eps,adapter,role=role,mode=mode)
        rows.extend(dict(e,**r) for e,r in zip(eps,replies))
    save(path,rows)
    print("EVAL",split,name,round(sum(r["decision_score"] for r in rows)/len(rows),3),flush=True)

def evaluation(split):
    for name,mode,role in BASELINES:
        evaluate(split,name,mode=mode,role=role)
    for key in keys():
        rep,r,arm=key
        if split=="test" and (arm=="static" or VARIANT!="rsi") and r<ROUNDS-1:
            continue
        name=model_name(key)
        adapter=read(CHECKPOINT/(name+".json"))["adapter"]
        evaluate(split,name,adapter)
        if VARIANT=="rsi" and arm=="on" and r==ROUNDS-1:
            evaluate(split,name+"-card",adapter,mode="card")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("all","freeze","fit","dev","test"))
    args=parser.parse_args()
    freeze()
    if args.stage=="freeze": return
    os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
    with workers():
        calibrate()
        if args.stage in ("all","fit"):
            fit()
        for split in ("dev","test"):
            if args.stage in ("all",split): evaluation(split)

if __name__=="__main__":
    main()
