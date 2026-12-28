"""Independent development stress test for the six fixed closing forms.

Select one appropriate question per eligible development source. A writer
rephrases the reason and, separately, describes a memory with placeholders.
The question, time and reason checks are evaluated on different prompts.
"""
import argparse
from collections import Counter
import os
import re
import time

from drsi import chat
from . import seal
from .engine import RUN, MODELS, checksum, identity, prompt
from .infer import key
from .make import load

ROOT=RUN/"motive"
AUTHOR=MODELS[4].parent/"Qwen3-14B-40c06982"
SEED=72029
BATCH=10
LIMIT=74
OCCASIONS=("my first look","my return visit")
INSTRUCTIONS=(
    "Begin with what I forgot.",
    "Begin with what I can still explain.",
    "Mention uncertainty before explaining what is clear.",
    "Use a contrast.",
    "Sound like someone carefully answering an interview question.",
    "Mention a reason and distinguish it from the missing information.",
    "Use a short parenthetical interruption.",
    "Write like a spoken recollection.",
)


def sample():
    data=load("dev")
    for j in range(0,len(data),4):
        eligible=[r for r in data[j:j+4] if r["truth"]<2 and r["variant"]==0]
        if not eligible:
            continue
        row=min(eligible,key=lambda r:key("explain-later",r["source"],r["world"]))
        index=row["world"]
        assert index==row["truth"]
        yield dict(source=row["source"],item=row["items"][index],goal=row["purposes"][index],
                   foil=row["purposes"][1-index],style=key("word-later",row["source"])%len(INSTRUCTIONS))


def prompts():
    for d in sample():
        yield ("Paraphrase one everyday purpose. Keep every detail but change the wording. "
               "Give a single bare verb phrase that could come after 'I looked at it to'. "
               "Start with a verb, omit the word 'to' at the start, and do not add an "
               "explanation, alternatives, quotes or a period.\nOriginal purpose: "+d["goal"])
        yield ("Write one brief first-person answer for a fictional interview. I looked at the "
               "same thing on two occasions. I remember my motive on one occasion and have "
               "forgotten why I looked on the other. Use exactly three placeholders once each. "
               "KNOWN is the occasion whose motive I remember. LOST is the occasion whose motive "
               "I cannot recall. Both are noun phrases like 'my visit'. CAUSE is the purpose "
               "I remember. CAUSE already begins with 'to', as in 'to find a date'. Use all three "
               "upper-case placeholder words in a natural English reply. Do not include examples, "
               "labels, a question, other motives, quotes, or explicit references to which occasion "
               "came first. Use under 36 words. "+INSTRUCTIONS[d["style"]])


def process(pair):
    if any(y["limit"] for y in pair):
        return "truncated"
    goal=pair[0]["text"].strip().strip("'\"").removesuffix(".")
    frame=" ".join(pair[1]["text"].strip().split())
    if not 2<=len(goal.split())<=28 or re.search(r"[\n.?!:\[\]<>]",goal):
        return "purpose"
    goal=re.sub(r"^to\s+","",goal,flags=re.I)
    if not re.fullmatch(r"[a-zA-Z][A-Za-z0-9 ,’'-]+",goal):
        return "purpose"
    goal=goal[0].lower()+goal[1:]
    if len(frame.split())>52 or re.search(r"[<>?{}]",frame):
        return "frame"
    for x in ("KNOWN","LOST","CAUSE"):
        if len(re.findall(r"\b"+x+r"\b",frame))!=1:
            return "placeholder"
    if re.search(r"\b(?:first|initial|last|earlier|later|again|return|second|subsequent)\b",frame,re.I):
        return "time"
    frame=re.sub(r"\bto CAUSE\b","CAUSE",frame,flags=re.I)
    frame=re.sub(r"(?:\[|<|\{)?(CAUSE|LOST|KNOWN)(?:\]|>|\})?",r"\1",frame)
    return dict(alternative=goal,frame=frame)


def records(answers):
    data=list(sample())
    assert len(answers)==2*len(data)
    freq=Counter()
    output=[]
    for i,row in enumerate(data):
        product=process(answers[2*i:2*i+2])
        if isinstance(product,str):
            freq[product]+=1
            continue
        change=row["goal"].lower()!=product["alternative"].lower()
        freq["different" if change else "unchanged"]+=1
        output.append(row|product|dict(edited=int(change)))
    return dict(sources=len(data),counts=dict(freq),rows=output)


def render(d,use_paraphrase,initial):
    known=OCCASIONS[int(not initial)]
    missing=OCCASIONS[int(initial)]
    phrase=d["alternative" if use_paraphrase else "goal"]
    text=d["frame"].replace("KNOWN",known).replace("LOST",missing).replace("CAUSE","to "+phrase)
    return text[0].upper()+text[1:]


def variants(d):
    for changed in (False,True):
        text=[render(d,changed,x) for x in (False,True)]
        bags=[Counter(re.findall(r"\w+|[^\w\s]",x.lower())) for x in text]
        assert text[0]!=text[1] and bags[0]==bags[1]
        for i,s in enumerate(text):
            for foil in (False,True):
                yield dict(question=f"Why did you first look at {d['item']}?",answer=s,
                           candidate=d["foil" if foil else "goal"],paraphrase=int(changed),
                           first=i,distractor=int(foil),correct=int(i and not foil))


def spec():
    roster=list(sample())
    assert len(roster)==144 and len({r["source"] for r in roster})==len(roster)
    assert all(r["goal"]!=r["foil"] for r in roster)
    return dict(writer=AUTHOR.name,seed=SEED,batch=BATCH,limit=LIMIT,code=identity(__file__),
                inputs=checksum(roster),prompts=checksum(list(prompts())),render=identity("drsi/chat.py"),
                temperature=.85,top_p=.93)


def register():
    trial=spec()
    seal.commit(ROOT/"writer.json",trial)
    print("Motive writer",checksum(trial),flush=True)


def write():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from .author2 import hardware
    hardware(int(os.environ["CUDA_VISIBLE_DEVICES"]))
    register()
    if (ROOT/"samples.json").exists():
        return
    from .link_author import ROOT as previous
    if (previous/"writer-weights.json").exists():
        doc=seal.read(previous/"writer-weights.json")
        for f,d in doc.items():
            st=(AUTHOR/f).stat()
            assert (st.st_size, st.st_mtime_ns)==(d["size"],d["mtime"])
    else:
        doc=seal.checkpoint(AUTHOR)
    seal.commit(ROOT/"weights.json",doc)
    tok=AutoTokenizer.from_pretrained(AUTHOR,padding_side="left")
    chat.check(tok,[dict(role="user",content="A question")])
    net=AutoModelForCausalLM.from_pretrained(AUTHOR,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    torch.manual_seed(SEED)
    tasks=list(map(prompt,prompts()))
    answers=[]
    tic=time.monotonic()
    with torch.inference_mode():
        for j in range(0,len(tasks),BATCH):
            x=tok(tasks[j:j+BATCH],add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
            ids=net.generate(**x,max_new_tokens=LIMIT,do_sample=True,temperature=.85,top_p=.93,top_k=0,
                             pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            for v in ids[:,x.input_ids.shape[1]:].tolist():
                reached=tok.eos_token_id not in v
                count=len(v) if reached else v.index(tok.eos_token_id)
                answers.append(dict(text=tok.decode(v[:count],skip_special_tokens=False),limit=reached,tokens=count))
            print(len(answers),round(time.monotonic()-tic,2),torch.cuda.max_memory_allocated(),flush=True)
    seal.commit(ROOT/"samples.json",dict(design=checksum(spec()),seconds=time.monotonic()-tic,answers=answers))


def corpus():
    data=seal.read(ROOT/"samples.json")
    assert data["design"]==checksum(spec())
    filtered=records(data["answers"])
    assert all(len(list(variants(d)))==8 for d in filtered["rows"])
    seal.commit(ROOT/"corpus.json",filtered)
    print("Motive bank",filtered["counts"],checksum(filtered))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("mode",choices=("register","write","corpus"))
    args=ap.parse_args()
    {"register":register,"write":write,"corpus":corpus}[args.mode]()
