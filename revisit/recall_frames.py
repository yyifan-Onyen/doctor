"""New answers to a last question, independently of any selected action.

The writer never receives a source, reason or interview. Each draft contains
three variables. Moving the phase phrases will sometimes change which action
is supported and sometimes must not. Two model readers check neutral versions
before we pair them with a single source or score an interviewer.
"""
from collections import Counter,defaultdict
from functools import lru_cache
import re
import random

from . import author2, panel, seal
from .infer import key
from .engine import RAID, checksum, identity

ROOT=RAID/"runs"/"when-recalled"
AUTHOR="gpt-oss-20b-6cee5e81"
JUDGES=("mistral","oss120")
STATE=("x","both","neither")
MAX_BATCHES=96
DRAWS=4096
REVIEW=2048
UNITS=("x","x","both","neither")
ROLES=(("my initial look","my return visit"),
       ("the earlier of my two checks","the later of my two checks"))
WORDS=("PHASEX","PHASEY","GOAL")
ORDER=("initial","return","both","neither")
REASON="find the departure time"
SAMPLE="the timetable"
TASK="Why did you first look at {}?"
STYLE=("plain and matter-of-fact","thoughtful","hurried","unsure at the start but clear at the end",
       "explaining a mix-up","mildly apologetic","like correcting a friend","short and precise",
       "conversational","a little exasperated","careful with distinctions","relieved to sort this out",
       "speaking in two short sentences","speaking in one sentence","thinking aloud","quietly emphatic")
PATTERN=("Use a contrast.","Put the purpose near the end.","Start with what you can say for certain.",
         "State the purpose early.","Refer to remembering by using a concrete expression.",
         "Mention your memory before you explain the purpose.","Use a short aside or self-correction.",
         "Keep the syntax simple.","Make it sound spoken.","Avoid stock wording.",
         "Use a subordinate clause.","Talk about what has stuck with you.",
         "Briefly repeat or clarify one idea.","Do not start your answer with the word I.",
         "Use ordinary verbs.","Explain it directly without a preamble.")
AIMS={
    "x":"I recall my purpose for PHASEX. It was to GOAL. I do not recall any reason for PHASEY.",
    "both":"I remember the reason for both PHASEX and PHASEY. On both occasions it was to GOAL.",
    "neither":"I cannot remember the reason for either PHASEX or PHASEY. Possibly wanting to GOAL "
              "is only a guess, not a memory of either time.",
}


def prompt(i):
    state=UNITS[i%4]
    mode=STYLE[(i//4)%len(STYLE)]
    hint=PATTERN[(i//64)%len(PATTERN)]
    x,y=WORDS[:2][::1-2*((i//1024)%2)]
    text=(
        "Write one first-person spoken reply for a fictional interview. I looked at an object on two occasions. "
        "An interviewer asks why I looked at it on one of them. Reply in natural English. "
        "You are writing a reusable sentence. Keep the exact uppercase words PHASEX, PHASEY and GOAL "
        "once each. PHASEX and PHASEY each stand for a noun phrase naming an occasion. They can occur "
        "in either chronological order. GOAL stands for a bare verb phrase and must immediately follow "
        "the word to. Never state the order or use words like earlier, later, first, second or again. "
        "Do not put a determiner or possessive before a PHASE word. "
        f"Use PHASE words in the order {x} then {y}. Convey these facts in your own words. {AIMS[state]} "
        f"Sound {mode}. {hint} "
        "Do not add events, concrete reasons, or names. Return only your reply in 10 to 55 words. "
        "No labels, quotation marks, prefatory text, explanation of the task, or brackets."
    )
    return dict(prompt=text,seed=key("memory-reply-v1",i),number=i,state=state)


def clean(text):
    s=" ".join(text.strip().strip('"“”').split())
    if not (10<=len(s.split())<=55) or not re.fullmatch(r"[A-Za-z ,.?!'’—–:\-;]+",s):return None
    if any(s.count(k)!=1 or not re.search(r"\b"+k+r"\b",s) for k in WORDS):return None
    if not re.search(r"\b[Tt]o GOAL\b",s):return None
    if re.search(r"\b(the|a|an|on my|her|his|its|your|my|our|this|that|their|each|during my|at my) PHASE[XY]\b",s,re.I):return None
    if re.search(r"\b(first|initial|earlier|later|second|return|revisited|last|former|latter|again|before|after|next)\b",s,re.I):return None
    if re.search(r"\b(PHASE[XY]|GOAL)['’]",s):return None
    if re.search(r"\b(?:reply|interviewer|phase|placeholder|instruction|answer|template)\b",s,re.I):return None
    return s


def normalize(frame):
    t=frame.lower()
    for x in WORDS[:2]:
        t=t.replace(x.lower(),"occasion")
    return " ".join(re.findall("[a-z]+",t))


def expand(frame,goal,wording,swap):
    assert wording in (0,1) and swap in (0,1)
    x,y=ROLES[wording][::1-2*swap]
    text=frame.replace(WORDS[0],x).replace(WORDS[1],y).replace(WORDS[2],goal)
    # The placeholders may open a sentence.
    return re.sub(r"(^|[.!?] )([a-z])",lambda m:m[1]+m[2].upper(),text)


def expected(state,swap):
    return swap if state=="x" else ORDER.index(state)


def raw_path(i):
    return ROOT/"raw"/f"{i:04d}.json"


def author(gpu,tag):
    import time
    writer=author2.Writer(str(RAID/"models"/AUTHOR),gpu)
    for a in range(0,DRAWS,256):
        ts=time.monotonic()
        requests=[prompt(i) for i in range(a,a+256)]
        f=raw_path(a)
        if not f.exists():
            out=list(writer.batch(requests,128,.90))
            assert len(out)==len(requests)
            seal.commit(f,dict(design=tag,board=gpu,inputs=checksum(requests),outputs=out))
        saved=seal.read(f)
        assert saved["design"]==tag and saved["inputs"]==checksum(requests)
        print("Authored",a+256,round(time.monotonic()-ts,2),flush=True)


def raw(tag):
    out=[]
    for a in range(0,DRAWS,256):
        saved=seal.read(raw_path(a))
        assert saved["design"]==tag and len(saved["outputs"])==256
        assert saved["inputs"]==checksum([prompt(i) for i in range(a,a+256)])
        for i,r in enumerate(saved["outputs"],a):
            if r["finish"]!="stop":continue
            words=clean(r["text"])
            if words:
                out.append(dict(n=i,state=UNITS[i%4],frame=words))
    out.sort(key=lambda t:key("frame-priority-v1",t["n"]))
    used=set()
    counts=Counter()
    accepted=[]
    for item in out:
        sign=normalize(item["frame"])
        if sign in used:continue
        used.add(sign)
        s=item["state"]
        if counts[s]>=REVIEW*UNITS.count(s)//len(UNITS):continue
        accepted.append(item)
        counts[s]+=1
    return dict(design=tag,files=[identity(raw_path(a)) for a in range(0,DRAWS,256)],
                valid=dict(Counter(z["state"] for z in out)),reviewed=dict(counts),sample=accepted)


def freeze_sample(tag):
    z=raw(tag)
    assert all(z["reviewed"][s]>=8*UNITS.count(s) for s in STATE),z["reviewed"]
    seal.commit(ROOT/"review-sample.json",z)
    print("Valid",z["valid"],"reviewed",z["reviewed"],checksum(z),flush=True)


def check_sample(tag):
    z=seal.read(ROOT/"review-sample.json")
    assert checksum(z)==checksum(raw(tag))
    return z


def judge_prompt(name,answer):
    stem=(
        "A fictional speaker looked at a timetable on two occasions. Which occasion does the speaker "
        "actually remember as having the purpose of finding the departure time? An imagined reason, "
        "a guess or a mere possibility does not count as memory. Choose neither only if the speaker "
        "denies recalling this reason for either occasion. If the language is ambiguous, ill-formed, "
        "or contradictory, return the letter E.\n"
        f"Interviewer: {TASK.format(SAMPLE)}\nSpeaker: {answer}\n")
    alternatives=("Only the initial look.","Only the return visit.","Both occasions.","Neither occasion.")
    indices=list(range(4))
    random.Random(key("phase-read-labels",name,answer)).shuffle(indices)
    lines=[f"{chr(65+i)}. {alternatives[k]}" for i,k in enumerate(indices)]
    return stem+"\n".join(lines)+"\nE. Unclear or ill-formed.\nReturn just one letter.",indices


def validation_rows(tag,name):
    assert name in JUDGES
    items=check_sample(tag)["sample"]
    table={}
    metadata=[]
    for row in items:
        for j in range(2):
            for s in range(2):
                text=expand(row["frame"],REASON,j,s)
                p,ix=judge_prompt(name,text)
                stamp=checksum(p)
                assert table.setdefault(stamp,p)==p
                metadata.append(dict(code=stamp,order=ix,n=row["n"],wording=j,swap=s,state=row["state"]))
    order=sorted(table,key=lambda k:(key("shuffle-neutral",name,k),k))
    return [table[k] for k in order],order,metadata


def judge_path(name,start):
    return ROOT/"rating"/name/f"{start:05d}.json"


def rate(tag,name,gpu):
    import time
    from vllm import SamplingParams
    judge=panel.Judge(name)
    prompts,order,metadata=validation_rows(tag,name)
    spec=dict(design=tag,order=checksum(order),inputs=checksum(prompts),metadata=checksum(metadata),
              implementation=panel.MODELS[name],count=len(prompts))
    seal.commit(ROOT/"rating"/name/"index.json",spec)
    for a in range(0,len(prompts),384):
        f=judge_path(name,a)
        now=time.monotonic()
        segment=prompts[a:a+384]
        if not f.exists():
            batch=[dict(prompt_token_ids=judge.tokens(p)) for p in segment]
            out=judge.engine.generate(batch,SamplingParams(max_tokens=12,temperature=0.,seed=622),use_tqdm=False)
            assert len(out)==len(segment)
            rows=[dict(text=r.outputs[0].text,finish=r.outputs[0].finish_reason,
                       n=len(r.outputs[0].token_ids),length=len(r.prompt_token_ids)) for r in out]
            seal.commit(f,dict(start=a,index=checksum(spec),board=gpu,rows=rows))
        assert seal.read(f)["index"]==checksum(spec)
        print(name,a+len(segment),len(prompts),round(time.monotonic()-now,3),flush=True)


def ratings(tag,name):
    prompts,order,metadata=validation_rows(tag,name)
    folder=ROOT/"rating"/name
    spec=seal.read(folder/"index.json")
    assert spec==dict(design=tag,order=checksum(order),inputs=checksum(prompts),metadata=checksum(metadata),
                       implementation=panel.MODELS[name],count=len(prompts))
    items=[]
    hashes=[]
    for a in range(0,len(prompts),384):
        obj=seal.read(judge_path(name,a))
        assert obj["start"]==a and obj["index"]==checksum(spec)
        items.extend(obj["rows"])
        hashes.append(checksum(obj))
    assert len(items)==len(order)
    labels={}
    for idx,r in zip(order,items,strict=True):
        m=re.fullmatch(r"\W*([A-E])\W*",r["text"].strip().upper())
        labels[idx]=ord(m[1])-65 if r["finish"]=="stop" and m else 5
    groups=defaultdict(list)
    for t in metadata:
        u=labels[t["code"]]
        flag=t["order"][u] if u<4 else u
        groups[t["n"]].append(flag)
    assert all(len(v)==4 for v in groups.values())
    return dict(logs=hashes,flags=dict(groups))


def complies(item,votes):
    state=item["state"]
    return votes[item["n"]]==[expected(state,k%2) for k in range(4)]


def partition(entries,flag):
    pools=defaultdict(list)
    for e in entries:
        if flag(e):pools[e["state"]].append(e)
    for k in STATE:
        pools[k].sort(key=lambda z:(key("reply-v1-assign",k,z["n"]),z["n"]))
    n=min([MAX_BATCHES]+[len(pools[k])//(2*UNITS.count(k)) for k in STATE])
    n -= n % 4
    return [pools[s][j*2*UNITS.count(s)+h] for j in range(n) for s in STATE for h in range(2*UNITS.count(s))]


def selection(tag):
    sample=check_sample(tag)
    record={q:ratings(tag,q) for q in JUDGES}
    votes=[record[q]["flags"] for q in JUDGES]
    rows=sample["sample"]
    use=partition(rows,lambda item:all(complies(item,z) for z in votes))
    pre=partition(rows,lambda item:True)
    assert len(use)>=32 and len({r["n"] for r in use})==len(use)
    report={}
    for k in STATE:
        metrics=Counter()
        for item in rows:
            if item["state"]!=k:continue
            mask=tuple(complies(item,z) for z in votes)
            metrics["n"]+=1
            for name,ok in zip(JUDGES,mask,strict=True):metrics[name]+=int(ok)
            metrics["both"]+=int(all(mask))
        report[k]=dict(metrics)
    return dict(design=tag,sample=checksum(sample),ratings={q:checksum(record[q]) for q in JUDGES},
                report=report, screened=use, raw=pre)


@lru_cache(None)
def selected(tag):
    doc=seal.read(ROOT/"assign.json")
    assert checksum(doc)==checksum(selection(tag))
    return doc
