"""Third-round intervention: supervise the model's own verified decisions on counterfactual pairs."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from ..benchmark import LETTERS, STATES, form,seed
from ..study import DATA,CHECKPOINT,OUT,SEEDS,evaluate,train
from ...study import immutable,filehash,read,save
from ...launch import workers

def register():
    immutable(OUT/"decision-training-protocol.json",dict(parent=filehash(OUT/"protocol.json"),
        source=filehash(Path(__file__)),when="Registered during first-wave collection/training before any trained development or test score.",
        question="Can supervising a verified evidence-dependent decision at R3 improve use of the patient's answer?",
        comparison="Versus ordinary R3 at all three seeds. Same R2 parent, exact on-policy rollout pool, cases, selected questions, steps, and batch. This intervention changes the final task and supervised token count.",
        eligibility="Both worlds of the pair must have achieved a 10/10 structured score on their selected training paths. Within each activity choose half of eligible pairs, rounded down, by a fixed hash.",
        targets="Replace the natural-language final target in those pairs with the model's own successful form selection, with its original shuffled options. No unseen attribute or partner reply is given to the student.",
        evaluation="Dev/test/stress, same inference without additional prompts. Primary intervention contrast is R3 verified minus ordinary R3 on structured score. Report strict twins and English outcomes. No checkpoint selection.",
        independence="A verified-self-training variant shares its parent, rollouts and selection with its within-seed R3 comparator."))

def dataset(rep):
    key=f"s{rep}-w2-on"
    original=read(DATA/(key+".json"))
    source={c["id"]:c for c in read(DATA/"wave2.json")}
    pairs=defaultdict(list)
    for r in original: pairs[source[r["id"]]["pair"]].append(r)
    eligible=defaultdict(list)
    for pair,episodes in pairs.items():
        if len(episodes)!=2: raise ValueError("Expected complete twins")
        if all(e["decision_score"]==10 for e in episodes):
            eligible[episodes[0]["family"]].append(pair)
    use={p for group in eligible.values() for p in sorted(group,key=lambda p:seed("verified",p))[:len(group)//2]}
    revised=[]
    for e in original:
        c=source[e["id"]]
        if c["pair"] in use:
            if list(e["decision"])!=c["truth"] or not {2*c["target"],2*c["target"]+1}<=set(e["questions"]):
                raise ValueError("No verified source decision")
            target=LETTERS[c["forms"].index(STATES.index(tuple(e["decision"])))]
            h=e["history"][:-1]+[dict(e["history"][-1],content=e["history"][-1]["content"]+"\n"+form(c))]
            e=dict(e,history=h,reply=target,valid=True,target_type="verified_decision")
        else:
            e=dict(e,target_type="original_reply")
        revised.append(e)
    dest=DATA/f"s{rep}-w2-verified.json"
    immutable(dest,revised)
    immutable(OUT/"verified-training"/f"{rep}.json",dict(rows=len(revised),eligible_pairs=sum(map(len,eligible.values())),
              decision_rows=2*len(use),source=filehash(DATA/(key+".json")),selected=filehash(dest)))
    return dest

def fit():
    gpus=[int(os.getenv("DRSI_TRAIN_GPU","2")),int(os.getenv("DRSI_STATIC_GPU","3"))]
    if len(set(gpus))!=2 or not set(gpus)<=set(range(4)): raise ValueError("Invalid GPUs")
    def run_seed(rep,gpu):
        parent=read(CHECKPOINT/f"s{rep}-on-r2.json")["adapter"]
        return train(rep,2,"verified",dataset(rep),parent,gpu)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run_seed,s,g) for s,g in zip(SEEDS[:2],gpus)]
        for j in jobs: j.result()
        run_seed(SEEDS[2],gpus[0])

def assess():
    os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
    with workers():
        for rep in SEEDS:
            name=f"s{rep}-verified-r3"
            adapter=read(CHECKPOINT/(name+".json"))["adapter"]
            for split in ("dev","test","stress"): evaluate(split,name,adapter)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("register","fit","eval"))
    stage=cli.parse_args().stage
    register()
    if stage=="fit": fit()
    if stage=="eval": assess()
