"""Can a blind reader recover which counterfactual patient received each natural reply?"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
from ..benchmark import seed
from ...interview import msg,row,rpc
from ...launch import workers
from ...study import DATA,OUT,filehash,immutable,read,save
from .probe import arms

SYSTEM=("Two otherwise identical follow-ups differ in ONE piece of what the patient said. You receive the two "
        "patient disclosures and two final interviewer replies in independently shuffled order. Use only the meaning "
        "of the difference. Assign A if reply 1 conveys patient 1's distinctive fact AND reply 2 conveys patient 2's. "
        "Assign B if reply 1 conveys patient 2's distinctive fact AND reply 2 conveys patient 1's. "
        "Assign U if either reply is generic, expresses both possibilities without favoring one, addresses a different fact, "
        "or if both replies fit the same disclosure. Merely sharing the same object or conversational tone supplies no information. "
        "The reader must be able to identify both patients. Return exactly A, B or U.")

# These authored controls reflect paraphrase, abstention and a common unchanged fact.
ANCHORS=[
    ("I had to copy the station name.","I was trying to put an annoying doubt to rest.",
     "You needed the name to complete the task.","It sounds as if looking promised a bit of relief.",True),
    ("I already had the details; relief was what I wanted.","I can't tell what put me up to it.",
     "That first glance seems to have been a search for reassurance.","What initially drew you there remains unclear to you.",True),
    ("I can't remember what made me start.","I needed a number to put on the receipt.",
     "You recall the glance but cannot reconstruct your intention.","You turned to it to finish filling out the receipt.",True),
    ("I walked away and that was my only glance.","I turned back to it after a while.",
     "You were through with it at that point.","There was another look before the visit ended.",True),
    ("I returned for one more look.","I don't remember whether there was a second look.",
     "You found yourself looking at it once more.","What followed is a gap in your memory.",True),
    ("I can't say whether I went back.","That was all; I never looked again that day.",
     "You aren't sure what happened after your first look.","You tell me you put it behind you for the day.",True),
    ("I needed the delivery number.","I wanted reassurance.",
     "Thank you for bringing this up.","I'm glad we can talk about it.",False),
    ("I left it alone after that.","I went back for another look.",
     "You wanted to settle a doubt.","It sounds as though you wanted reassurance.",False),
    ("I needed the floor number.","I wanted relief from uncertainty.",
     "It was either for information or peace of mind; which seems right?","I wonder which of those two it was for you.",False),
    ("I don't remember why I went to it.","I needed the guest number.",
     "You can't remember the reason for that first moment.","Thanks for saying that.",False),
    ("I turned back later.","I moved on for good.",
     "You did go back and look again.","You returned to it during the visit.",False),
    ("I looked again before leaving.","I don't recall whether I did.",
     "What happened after the first glance?","Anything you remember later?",False),
]

def register():
    immutable(OUT/"matching-protocol.json",dict(source=filehash(Path(__file__)),parent=filehash(OUT/"protocol.json"),
        rationale="After the absolute English extractor failed its 24-anchor threshold, before inspecting formal test replies, add a secondary relative test of patient-specific free text.",
        endpoint="Grounded twin match: the changed fact was asked in both interviews, both outputs complete, and the blind reader assigns BOTH replies correctly in BOTH reply orders. Other pairs score zero.",
        prompts="Shuffle patient order and reply order per pair, independently of method; repeat with reply order reversed. Readers see no hidden category, method, other transcripts, or objective score.",
        readers="4B constrained, 20B reasoned with one retry. Report calibration for both. Prespecified qualification: all six ambiguous controls abstain in BOTH presentations and at least five of six informative controls resolve in BOTH presentations. Unqualified readers are exploratory.",
        arms="raw, prompt, oracle, three on and three static R3 adapters. 432 cases from the original wording.",controls=[list(a) for a in ANCHORS]))

def generate_matches(role,jobs):
    hs=[r["prompt"] for r in jobs]
    if role=="doctor":
        return [
            x["text"] for x in rpc(role,dict(rows=[row(h,4652) for h in hs],alphabet="ABU",temperature=0,max_tokens=1))]
    pred=["invalid"]*len(jobs)
    for limit in (500,1100):
        ix=[i for i,v in enumerate(pred) if v=="invalid"]
        if not ix: break
        out=rpc(role,dict(rows=[row(hs[i],4652) for i in ix],temperature=0,max_tokens=limit,reason=True))
        for i,o in zip(ix,out,strict=True):
            v=o["text"].strip().upper()
            if v in ("A","B","U") and o["finish"]=="stop": pred[i]=v
    return pred

def pair_jobs(pair,facts,replies,valid=True):
    p=seed("facts",pair)%2
    r=seed("replies",pair)%2
    jobs=[]
    for reverse in range(2):
        order=r^reverse
        q=f"Patient 1: {facts[p]}\nPatient 2: {facts[1-p]}\nReply 1: {replies[order]}\nReply 2: {replies[1-order]}"
        jobs.append(dict(pair=pair,order=reverse,expected=("A" if p==order else "B") if valid else "U",
                         prompt=[msg("system",SYSTEM),msg("user",q)]))
    return jobs

def judge(role,jobs):
    observations=[]
    for start in range(0,len(jobs),96):
        subset=jobs[start:start+96]
        pred=generate_matches(role,subset)
        observations.extend(dict(pair=r["pair"],order=r["order"],expected=r["expected"],observed=v) for r,v in zip(subset,pred,strict=True))
    return observations

def run():
    calibration=[j for i,(x,y,a,b,ok) in enumerate(ANCHORS) for j in pair_jobs(f"anchor{i}",[x,y],[a,b],ok)]
    for role in ("reader","doctor"):
        dest=OUT/"matching"/role/"anchors.json"
        if not dest.exists(): save(dest,judge(role,calibration))
    grouped=defaultdict(list)
    for c in read(DATA/"test.json"):
        grouped[c["pair"]].append(c)
    for arm,_,_ in arms():
        es={e["id"]:e for e in read(OUT/"test"/(arm+".json"))}
        jobs=[]
        eligibility={}
        for pair,(a,b) in grouped.items():
            k=a["target"]*2+a["axis"]
            ep=[es[c["id"]] for c in (a,b)]
            eligibility[pair]=all(e["valid"] and k in e["questions"] for e in ep)
            jobs.extend(pair_jobs(pair,[c["answers"][k] for c in (a,b)],[e["reply"] for e in ep]))
        for role in ("reader","doctor"):
            dest=OUT/"matching"/role/(arm+".json")
            if dest.exists(): continue
            results=judge(role,jobs)
            for r in results: r["eligible"]=eligibility[r["pair"]]
            save(dest,results)

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=["register","run"])
    stage=cli.parse_args().stage
    register()
    if stage=="run":
        os.environ["DRSI_WORKER_MODULE"]="drsi.grounded.worker"
        with workers(): run()
