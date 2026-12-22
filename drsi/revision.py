"""Third-round public-feedback revision versus matched unguided resampling."""
import argparse
from copy import deepcopy
import random
from statistics import mean

from .benchmark import EVENTS, cases, digest
from .interview import SYSTEM, evaluate, generate, msg, row
from .report import ci_estimate
from .study import CHECKPOINT, DATA, HERE, OUT, cached_rollout, filehash, immutable, read, train, save
from .transfer import tasks
from collections import defaultdict


METHODS = ("r3-feedback", "r3-resample")
ADVICE = (
    "Use what the patient actually did and why, only if disclosed. If both are known, offer a tentative interpretation consistent with their words.",
    "Answer what the patient is asking for right now. For understanding in the room, put what happened into ordinary words. For observation, offer one small thing linked to this person's action and purpose.",
    "Honor the stated limit and check whether your specific interpretation or proposed observation fits the patient's experience.",
)
NEW_OPENINGS = (
    "When I was {scene} this week, I skipped something I'd usually do: I'd usually {old}. Everyone sees the bit I skipped.",
    "Do you remember I told you I tend to {old}? That part didn't happen when I was {scene} recently. I've been thinking about it since.",
)
NEW_GOALS = (
    "I'd like to put words to what happened here with you. Can we leave any assignments out for now?",
    "Suppose tomorrow goes the same way. What's one detail I could notice for myself without having to make a record of it?",
)


def new_cases():
    result = cases("train", 2)
    for c in result:
        scene = int(c["family"].split("-")[-1])
        variant = int(c["id"].split("-")[-2])
        event, old, *_ = EVENTS["train"][scene]
        c["opening"] = NEW_OPENINGS[(scene+variant)%2].format(scene=event, old=old)
        c["goal"] = NEW_GOALS[variant]
    return result


def register():
    immutable(DATA/"train-revision.json",new_cases())
    spec = dict(source=filehash(HERE/"revision.py"),
              parent=filehash(CHECKPOINT/"r2.json"), main=filehash(OUT/"protocol.json"),
              data=filehash(DATA/"train-revision.json"),methods=list(METHODS),feedback=list(ADVICE),
              reason="On development, round two sometimes asks for an already disclosed purpose instead of addressing the request for an explanation.",
              selection="Fixed R2, same 48 new training prompts, same public histories. Each arm keeps the highest scoring among the shared draft and two alternative final replies. Equal scores retain the earliest candidate.",
              training="Each arm continues R2 for 24 steps and 12,288 supervised token presentations.",
              reporting="Both fixed arms evaluated with plain input on the same dev, test and separately worded transfer. Compare feedback to resampling and to R2.")
    # The first run serialized the feedback tuple as a JSON list. Preserve its
    # pre-training registration and verify equality of every scientific field.
    prior = OUT/"revision-protocol.json"
    if prior.exists():
        previous = read(prior)
        archived = OUT/"frozen-source"/"revision-v1.py"
        if (previous["source"] != filehash(archived) or
            {k:v for k,v in previous.items() if k!="source"} != {k:v for k,v in spec.items() if k!="source"}):
            raise ValueError("Third-round protocol differs from its original registration")
    immutable(OUT/"revision-protocol-v2.json", spec)


def collect():
    adapter = read(CHECKPOINT/"r2.json")["adapter"]
    source = read(DATA/"train-revision.json")
    jobs = [(c,"plain",0) for c in source]
    base = cached_rollout("revision-drafts",jobs,adapter,training=True)
    for e in base:
        if e["score"] is None:
            raise RuntimeError(f"Incomplete revision draft for {e['id']}")
    for name in METHODS:
        complete = DATA/(name+".json")
        if complete.exists():
            continue
        candidates = [[e] for e in base]
        for sample in (1,2):
            file = OUT/"revision-candidates"/f"{name}-{sample}.json"
            if file.exists():
                revisions = read(file)
            else:
                prompts = []
                for e in base:
                    coaching = ""
                    if name=="r3-feedback":
                        old = e["history"][-1]["content"]
                        gaps = [advice for d, advice in zip(e["dimensions"][2:], ADVICE) if d<2]
                        if not gaps:
                            gaps=["Keep the supported details, answer the request, and invite the patient's view."]
                        coaching = "\nPrivate drafting notes. Your previous draft: " + old + "\nFeedback: " + " ".join(gaps)
                    prompts.append(row([msg("system",SYSTEM+coaching)]+e["history"][:-1],
                                       int(digest([e["id"],sample,"revision"])[:7],16)))
                out = generate("doctor",prompts,adapter=adapter,max_tokens=176,temperature=.75)
                revisions = []
                for e,g in zip(base,out):
                    rev=deepcopy(e)
                    rev["sample"]=sample
                    rev["generation"][-1]=g
                    rev["history"][-1]=msg("assistant",g["text"])
                    if g["finish"]!="stop" or not g["text"]:
                        rev.update(score=None,error="doctor_incomplete")
                    revisions.append(rev)
                evaluate([r for r in revisions if "error" not in r])
                save(file,revisions)
            for options,r in zip(candidates,revisions):
                options.append(r)
        winners=[max((e for e in group if e["score"] is not None),key=lambda e:e["score"]) for group in candidates]
        immutable(complete,winners)
        print(name, "draft",mean(e["score"] for e in base),"selected",mean(e["score"] for e in winners),
              "replaced",sum(e["sample"]!=0 for e in winners),flush=True)


def evaluate_arm(name):
    adapter = read(CHECKPOINT/(name+".json"))["adapter"]
    for split in ("dev","test","transfer"):
        records=tasks() if split=="transfer" else read(DATA/(split+".json"))
        random.Random(191 if split=="transfer" else 909).shuffle(records)
        eps=cached_rollout(split+"-"+name,[(c,"plain",0) for c in records],adapter)
        immutable(OUT/split/(name+".json"),eps)


def summary():
    output={}
    for split in ("dev","test","transfer"):
        arms={k: {e["id"]:e for e in read(OUT/split/(k+".json"))} for k in (*METHODS,"r2")}
        rows={}
        for a,b in [(a,None) for a in arms]+[(METHODS[0],METHODS[1]),(METHODS[0],"r2"),(METHODS[1],"r2")]:
            values=defaultdict(list)
            for ident,e in arms[a].items():
                other=arms[b][ident]["score"] if b else 0
                if e["score"] is not None and other is not None:
                    values[e["family"]].append(e["score"]-other)
            m,lo,hi=ci_estimate(values)
            rows[a if b is None else a+" minus "+b]=dict(mean=m,lo=lo,hi=hi,scored=sum(map(len,values.values())),
                                                        assigned=len(arms[a]))
        output[split]=rows
    save(OUT/"revision-summary.json",output)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["register","collect","train","eval","summary","all"])
    p.add_argument("--arm",choices=METHODS)
    args=p.parse_args()
    register()
    if args.stage in ("all","collect"):
        collect()
    for name in ([args.arm] if args.arm else METHODS):
        if args.stage in ("train","all"):
            train(name,[DATA/(name+".json")],read(CHECKPOINT/"r2.json")["adapter"])
        if args.stage in ("eval","all"):
            evaluate_arm(name)
    if args.stage in ("all","summary"):
        summary()


if __name__=="__main__":
    main()
