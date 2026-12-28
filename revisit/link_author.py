"""A new writer for the two-link stress test. No solver is involved in collection.

Two propositions per sentence, one perfect matching per proposition pair.
The intended interpretation is fixed before generation. A different model
can independently check each sentence in both option orders.
"""
import argparse
from collections import Counter
import itertools
import os
import re
import time

from drsi import chat
from . import seal
from .engine import checksum,identity,MODELS,prompt
from .link_keys import ROOT as PARENT
from .record import Turn,passages

ROOT=PARENT/"paraphrases"
ITEMS=("the map","the ticket")
SHAPES=("star","ring")
COLORS=("green","yellow")
STYLES=(
    "Describe the pairings directly in your own words.",
    "Describe one observation, then contrast it with the other.",
    "Try a change of grammatical subject between the two clauses of each sentence.",
    "Give one positive match, then account for what was left.",
    "First mention a possibility you discarded before explaining what you actually used.",
    "State the two pairings in passing as you recount making your notes.",
    "Express both matchings by describing which pairings you ruled out. Be unambiguous.",
    "Vary the order of the two noun phrases on opposite sides of each matching.",
)
SEED=41921
BATCH=12
TOKENS=105
MODEL=MODELS[4].parent/"Qwen3-14B-40c06982"
SLOTS=ITEMS+SHAPES+COLORS


def prompts():
    for k,style in enumerate(STYLES):
        for a,b,reverse,j in itertools.product((0,1),repeat=4):
            s=[f"{ITEMS[i]} has a {SHAPES[i^a]}" for i in (j,1-j)]
            t=[f"the {SHAPES[i]} is {COLORS[i^b]}" for i in (j^a,1-j^a)]
            spec=[" & ".join(p) for p in [s,t][::1-2*reverse]]
            text=("You are retelling how you marked two items in a notebook. You put a different "
                  "shape on each item. The two shapes had different colours. Retell both facts "
                  "below in English, one complete sentence per line. Stay faithful to the facts. "
                  "Use the exact phrases 'the map' and 'the ticket' once each in the sentence "
                  "about objects. Use 'green' and 'yellow' once each in the colour sentence. "
                  "Each sentence must contain both 'star' and 'ring' exactly once. Keep the "
                  "two facts in the given order. Use no other object, symbol or colour names. "
                  "Use plain English with no names, preamble, headings, lists or quotation marks. "
                  "End each line with a period. Keep each line under 30 words. "+style+
                  "\nFirst fact: "+spec[0]+".\nSecond fact: "+spec[1]+".")
            yield dict(style=k,a=a,b=b,reverse=reverse,order=j,prompt=text)


def extract(row,text):
    s=" ".join(text.strip().split())
    # Only form and occurrence checks. Do not reject swaps or low scores.
    if not s.endswith(".") or s.count(".")!=2 or "?" in s or "!" in s:
        return "format",None
    pair=s[:-1].split(". ")
    if len(pair)!=2 or not (s[0].isalpha() and pair[1][0].isalpha()):
        return "format",None
    if any(len(line.split())>38 for line in pair):
        return "length",None
    first,last=pair[::1-2*row["reverse"]]
    for txt,required,extras in [(first,ITEMS+SHAPES,COLORS),(last,SHAPES+COLORS,ITEMS)]:
        for phrase in required+extras:
            n=len(re.findall(r"\b"+re.escape(phrase)+r"\b",txt,re.I))
            if n!=int(phrase in required):
                return "mentions",None
    # The optional article in a paraphrase must not conceal another entity.
    if any(len(re.findall(r"\b"+name+r"\b",s,re.I))!=1 for name in ("map","ticket")):
        return "mentions",None
    return "ok",s


def split(s):
    # Only surface strings, including for the validator. The two input
    # sentences may be supplied in either order.
    pair=s[:-1].split(". ")
    if ITEMS[0] not in pair[0].lower():
        pair.reverse()
    assert ITEMS[0] in pair[0].lower() and COLORS[0] in pair[1].lower()
    return pair


def transform(s,i,j):
    parts=s[:-1].split(". ")
    out=[]
    for t in parts:
        swap=i if ITEMS[0] in t.lower() else j
        if swap:
            t=re.sub(r"\b(star|ring)\b",lambda m:("ring" if m[0].lower()=="star" else "star"),t,flags=re.I)
        out.append(t)
    return ". ".join(out)+"."


def turn(s):
    # Identical scaffold in every key-only call. Neither the opening
    # nor the account occurs in the normalized neural inputs.
    t=Turn("I checked the map and the ticket. Can we go over that?",
           "Key. "+s+"\nAccount. I went back to green, but saw yellow only once.",())
    e=passages(t.opening,t.response)
    assert e.marks==COLORS and e.items==ITEMS
    return t


def retain(data):
    freq=Counter()
    outputs=[]
    seen=set()
    for j,(row,item) in enumerate(zip(prompts(),data,strict=True)):
        typ,s=extract(row,item["text"])
        if item["limit"]:
            typ,s="limit",None
        if s is None:
            freq[typ]+=1
            continue
        # Deduplicate up to local renaming and the order of the two
        # sentences. Retain the earliest row without looking at labels.
        strings=[transform(s,a,b) for a,b in itertools.product((0,1),repeat=2)]
        bags=[Counter(re.findall(r"\w+|[^\w\s]",x.lower())) for x in strings]
        assert len(set(strings))==4 and all(b==bags[0] for b in bags)
        identity=min(tuple(split(x.lower())) for x in strings)
        if identity in seen:
            freq["duplicate"]+=1
            continue
        seen.add(identity)
        freq["ok"]+=1
        outputs.append({k:v for k,v in row.items() if k!="prompt"}|dict(raw=j,key=s))
    return dict(counts=dict(freq),rows=outputs)


def design():
    return dict(code=identity(__file__),order=checksum(list(prompts())),seed=SEED,writer=MODEL.name,
                batch=BATCH,limit=TOKENS,controls="all four sentence-local exchanges",
                rendering=identity("drsi/chat.py"),temperature=.9,top_p=.94)


def register():
    stamp=design()
    seal.commit(ROOT/"writer.json",stamp)
    print("writer",checksum(stamp),len(list(prompts())),flush=True)


def collect():
    from .author2 import hardware
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device=int(os.environ["CUDA_VISIBLE_DEVICES"])
    hardware(device)
    register()
    seal.commit(ROOT/"writer-weights.json",seal.checkpoint(MODEL))
    if (ROOT/"raw.json").exists():
        print("Readonly collection exists")
        return
    rng=SEED
    torch.manual_seed(rng)
    tokenizer=AutoTokenizer.from_pretrained(MODEL,padding_side="left")
    chat.check(tokenizer,[dict(role="user",content="How?")])
    model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.bfloat16,attn_implementation="sdpa").to("cuda:0").eval()
    reqs=[prompt(x["prompt"]) for x in prompts()]
    answers=[]
    start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(reqs),BATCH):
            enc=tokenizer(reqs[i:i+BATCH],add_special_tokens=False,padding=True,return_tensors="pt").to("cuda:0")
            ids=model.generate(**enc,max_new_tokens=TOKENS,do_sample=True,temperature=.9,top_p=.94,
                               top_k=0,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
            for arr in ids[:,enc.input_ids.shape[1]:].tolist():
                limit=tokenizer.eos_token_id not in arr
                end=arr.index(tokenizer.eos_token_id) if not limit else len(arr)
                out=tokenizer.decode(arr[:end],skip_special_tokens=False)
                answers.append(dict(text=out,limit=limit,tokens=end))
            print(len(answers),round(time.monotonic()-start,1),int(torch.cuda.max_memory_allocated()),flush=True)
    assert len(answers)==len(reqs)
    seal.commit(ROOT/"raw.json",dict(design=checksum(design()),answers=answers,seconds=time.monotonic()-start))
    print("writer complete",len(answers))


def materialize():
    data=seal.read(ROOT/"raw.json")
    assert data["design"]==checksum(design())
    accepted=retain(data["answers"])
    seal.commit(ROOT/"corpus.json",accepted)
    print(accepted["counts"],checksum(accepted))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=("register","collect","corpus"))
    a=ap.parse_args()
    dict(register=register,collect=collect,corpus=materialize)[a.command]()

