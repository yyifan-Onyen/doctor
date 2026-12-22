"""Change the interpretation format while holding both patient disclosures fixed."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import random
from statistics import mean

from ..benchmark import LETTERS, response, score, seed, start
from ..results import estimate, write_csv
from ..rollout import infer
from ..study import CHECKPOINT, DATA, OUT, SEEDS, filehash, immutable, read, save
from ...interview import msg
from ...launch import workers


OPTIONS = (
    ("There was information or a task the patient needed to deal with.",
     "The patient wanted relief from doubt.",
     "The account does not establish what prompted the first look."),
    ("The patient carried on without looking again.",
     "The patient went back to the detail.",
     "The account does not establish whether the patient looked again."),
)
QUESTIONS = ("Which description fits what prompted the first look at {focus}?",
             "Which description fits what happened after the first look at {focus}?")
LABELS = "123"
ARMS = ("raw", "on-r1", "on-r2", "on-r3", "static-r3", "verified-r3")


def register():
    immutable(OUT/"format-protocol.json", dict(
        parent=filehash(OUT/"protocol.json"), source=filehash(Path(__file__)),
        timing="Added after development observations of ordinary and verified R3, before any held-out evaluation.",
        design="Supply identical target disclosures, as in the fixed-evidence probe. Branch into two independent three-way questions. Use new descriptions, shuffled per axis/pair and numeric labels, with no nine-way menu.",
        endpoints="Exact two-attribute score and strict twin accuracy across the same 432 assigned cases; average seeds within activity. Paired contrasts compare verified R3 to ordinary R3 and raw.",
        arms=list(ARMS), interpretation="Secondary transfer diagnostic conditional on the same case inventory. No additional training."))


def prompt(case, axis):
    focus=case["focus"]
    choices=list(range(3))
    random.Random(seed("numeric-form",case["pair"],axis)).shuffle(choices)
    questions=[2*case["target"],2*case["target"]+1]
    history=[msg("system","You are interviewing a simulated patient. Follow the instructions for each question."),
             msg("user",start(case))]
    for turn,q in enumerate(questions):
        history.append(msg("assistant",LETTERS[case["menus"][turn].index(q)]))
        history.append(msg("user",response(case,questions[:turn+1],turn)))
    menu="\n".join(f"{i+1}. {OPTIONS[axis][k]}" for i,k in enumerate(choices))
    history[-1]=msg("user",history[-1]["content"]+"\n"+QUESTIONS[axis].format(focus=focus)+" Answer with the number only.\n"+menu)
    return history,choices


def run():
    cases=read(DATA/"test.json")
    estimates={}
    for arm in ARMS:
        arms=["raw"] if arm=="raw" else [f"s{s}-{arm}" for s in SEEDS]
        by_seed=[]
        for name in arms:
            path=OUT/"format-transfer"/(name+".json")
            if not path.exists():
                adapter=None if name=="raw" else read(CHECKPOINT/(name+".json"))["adapter"]
                rows=[]
                for offset in range(0,len(cases),128):
                    batch=cases[offset:offset+128]
                    votes=[]
                    for axis in range(2):
                        histories,order=zip(*(prompt(c,axis) for c in batch))
                        answers=infer("doctor",histories,[1907]*len(batch),adapter=adapter,alphabet=LABELS,limit=1)
                        votes.append([opts[LABELS.index(a["text"])] for opts,a in zip(order,answers,strict=True)])
                    rows.extend(dict(id=c["id"],decision=[a,b]) for c,a,b in zip(batch,*votes,strict=True))
                save(path,rows)
            records=read(path)
            if [r["id"] for r in records]!=[c["id"] for c in cases]: raise ValueError("Changed held-out cases")
            pairs=defaultdict(list)
            for c,r in zip(cases,records,strict=True):
                pairs[c["family"],c["pair"]].append(score(c,[2*c["target"],2*c["target"]+1],r["decision"]))
            activities=defaultdict(list)
            for (family,_),values in pairs.items():
                if len(values)!=2: raise ValueError("Incomplete pair")
                activities[family].append((mean(values),100*all(x==10 for x in values)))
            by_seed.append({f:tuple(map(mean,zip(*vs))) for f,vs in activities.items()})
        estimates[arm]={f:tuple(map(mean,zip(*(x[f] for x in by_seed)))) for f in by_seed[0]}
    result=[]
    for a,activities in estimates.items():
        for i,metric in enumerate(("structured","twins")):
            for b in (("absolute","raw","on-r3") if a=="verified-r3" else ("absolute",)):
                values=[v[i]-(0 if b=="absolute" else estimates[b][f][i]) for f,v in sorted(activities.items())]
                result.append(dict(arm=a,reference=b,metric=metric,**estimate(values)))
    write_csv("format_transfer.csv",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("register","run"))
    args=parser.parse_args()
    register()
    if args.stage=="run":
        os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
        with workers(): run()
