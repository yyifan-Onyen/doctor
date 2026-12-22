"""Independent wording stress test, alternate extraction model, and sealed annotation material."""
import argparse
import csv
from pathlib import Path
import random
from ..benchmark import QUESTIONS, manifest, seed
from ..rollout import labels
from ..reader import prompt
from ..study import DATA,OUT,CHECKPOINT,SEEDS,immutable,read,save,filehash,evaluate
from ...interview import msg
from ...launch import workers
from ...benchmark import digest
import os

WHY=(
    ("I had a job on my hands: I had to {need}. If that job hadn't come up I'd have left it there.",
     "It was for one piece of business, to {need}. The worry turned up afterward."),
    ("The necessary details were already in my pocket, so to speak. I wanted that nagging 'what if' to go quiet.",
     "I could have carried on with the job as it stood. I was after that feeling of 'yes, that's definitely fine'."),
    ("The start is the part I can't reconstruct. I'd be making it up if I picked a reason.",
     "Ask me what set it off and I run out of memory. That first intention could have gone either way."))
LATER=(
    ("My attention went on to the next part of the day. That first look was the last one I gave it.",
     "After that I joined the group. I left that detail untouched for the remainder of the visit."),
    ("There was a gap. Then, before heading home, I found myself back at that detail for another look.",
     "My friend was ready to go when I turned back to look at the same thing a second time."),
    ("I lose the thread right there. If there was another look or if I moved on, I couldn't tell you which.",
     "The next bit comes back in fragments. I have no reliable memory of coming back to it or leaving it alone."))
ALTERNATE_QUESTIONS=(
    ("What was behind your first glance at {}?", "What did that first contact with {} serve for you?"),
    ("Where did things go after your initial look at {}?", "Could you tell me what followed that first glance at {}?"),
)

def register():
    path=Path(__file__).parents[1]/"scenes.tsv"
    with path.open() as f:
        scenes=[r[1:] for r in csv.reader(f,delimiter="\t") if r[0]=="test"]
    rows=manifest("test")
    from ..benchmark import REASONS,OUTCOMES
    for c in rows:
        fam=int(c["family"].split("-")[1])
        scene,a,need_a,b,need_b=scenes[fam]
        rng=random.Random(seed("new-writing",c["pair"]))
        c["opening"]=f"When I describe {scene}, {b} and {a} both come to mind. Let's take up just {c['focus']} this time."
        for j,(noun,need) in enumerate(((a,need_a),(b,need_b))):
            for axis,(old,new) in enumerate(((REASONS,WHY),(OUTCOMES,LATER))):
                k=2*j+axis
                state=next(x for x in range(3) if c["answers"][k] in [t.format(need=need) for t in old[x]])
                c["answers"][k]=rng.choice(new[state]).format(need=need)
                c["questions"][k]=rng.choice(ALTERNATE_QUESTIONS[axis]).format(noun)
    immutable(DATA/"stress.json",rows)
    immutable(OUT/"supplement-protocol.json",dict(
        primary_protocol=filehash(OUT/"protocol.json"),stress_cases=digest(rows),
        wording="Same 432 latent test cases, locked new wording for both evidence axes, openings and question menus; no additional independent families.",
        arms=["raw","prompt","oracle"]+[f"s{s}-{a}-r3" for s in SEEDS for a in ("on","static")],
        alternate_reader="Blind raw 4B extracts both attributes from complete held-out test replies; compare with 20B and recompute primary difference.",
        transfer="Legacy unconstrained English questions and responses on original 48 + confirmation 24; original reader/4B baseline; six R3 adapters. Exploratory known benchmarks.",
        human_pack="Unrated 72 anonymized final replies (24 per arm across raw, on R3, static R3) plus six unlabeled duplicate replies; select within activities without looking at correctness.",
        implementation=filehash(Path(__file__)),main_controller=filehash(Path(__file__).parents[1]/"study.py")))
    return rows

def arms():
    yield "raw",None,"plain"
    yield "prompt",None,"card"
    yield "oracle",None,"oracle"
    for s in SEEDS:
        for arm in ("on","static"):
            name=f"s{s}-{arm}-r3"
            yield name,read(CHECKPOINT/(name+".json"))["adapter"],"plain"

def alternate():
    cases={c["id"]:c for c in read(DATA/"test.json")}
    for name,_,_ in arms():
        dest=OUT/"alternate"/(name+".json")
        if dest.exists(): continue
        rows=read(OUT/"test"/(name+".json"))
        result=[]
        for i in range(0,len(rows),128):
            batch=rows[i:i+128]
            votes=[]
            for k in range(2):
                prompts=[prompt(e["reply"],cases[e["id"]]["focus"],k) for e in batch]
                votes.append(labels("doctor",prompts,[1763+k]*len(batch),"ABCD"))
            result.extend(dict(id=e["id"],meaning=list(v)) for e,v in zip(batch,zip(*votes)))
        save(dest,result)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("register","run"))
    stage=p.parse_args().stage
    register()
    if stage=="run":
        os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
        with workers():
            for name,weights,mode in arms():
                evaluate("stress",name,weights,mode)
            alternate()

if __name__=="__main__":
    main()
