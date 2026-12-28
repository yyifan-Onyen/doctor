"""Verify competing interpretations of an interview key with the same answer words.

This is a CPU-only supplement. It has its own registration and can never
replace a primary output. All demonstration signs come from the earlier
1,280 final action scores. In each comparison the text is identical up to
the last claim, or up to the order of two offered assignments.
"""
import argparse
import itertools
import math
import os
import random
import time

from . import induction, link_author, link_diverse, seal, weak_read
from .engine import MODELS, RUN, checksum, identity, prompt
from .infer import key
from .make import load
from .record import public

ROOT = RUN / "table-checks"
TEMPLATES = ("Red goes on the card and blue goes on the slip.",
             "Blue goes on the card and red goes on the slip.")
STYLES = ("bare", "demonstrated", "placebo")
TASKS = ("verify", "choose")
OPTIONS = ("A", "B")
LIMIT = 1024
BATCH = 4
CPUS = 6
SEED = 331
GUIDE = ("A speaker used two colours, one per item. Read each independent statement as the speaker "
         "ultimately intends. Use only personal decisions. A suggestion matters only if accepted.")
INSTRUCTIONS = {
    "verify": "Does the claim give the speaker's final key? Answer A for yes or B for no.",
    "choose": "Which of A and B gives the speaker's final key? Answer with the letter.",
}


def line(x, task, flip):
    assert flip in (0,1)
    if task=="verify":
        return f"Statement: {x}\nClaim: {TEMPLATES[flip]}\nAnswer:"
    choices = [TEMPLATES[i ^ flip] for i in range(2)]
    return f"Statement: {x}\nA. {choices[0]}\nB. {choices[1]}\nAnswer:"


def prefix(b,task,mode):
    doc = induction.learned(b)
    order = sorted(doc["dictionary"])
    rng = random.Random(key("rival-table",SEED))
    rng.shuffle(order)
    flips = [0,1,1,0,0,1,0,1]
    assert len(order)==8
    # Exactly two examples of each truth and each proposed interpretation.
    # For the placebo, exchange two truths within each pair of proposals,
    # preserving the displayed number of A and B replies at each orientation.
    bybit = [[s for s in order if doc["dictionary"][s]["direction"]==j] for j in range(2)]
    assert len(bybit[0])==len(bybit[1])==4
    layout = [(s,bit,ix % 2,ix // 2) for bit in (0,1) for ix,s in enumerate(bybit[bit])]
    data = {s:(bit,orientation,perturb) for s,bit,orientation,perturb in layout}
    assert sorted(ori for _,ori,_ in data.values())==sorted(flips)
    messages = [GUIDE,INSTRUCTIONS[task]]
    if mode!="bare":
        demo = []
        for x in order:
            bit, ori, group = data[x]
            bit ^= int(mode=="placebo" and group==1)
            answer = OPTIONS[bit ^ ori]
            demo.append((ori,answer))
            messages.append(line(x,task,ori)+" "+answer)
        assert all(demo.count(t)==2 for t in itertools.product((0,1), OPTIONS))
    messages.append("Now decide one new case. Output A or B only.")
    return "\n".join(messages)+"\n"


def bank(part):
    if part=="links":
        rows = seal.read(link_diverse.ROOT/"corpus.json")["rows"]
        result = []
        for r in rows:
            for u,v in itertools.product((0,1), repeat=2):
                text = link_author.transform(r["key"],u,v)
                result.append(induction.coo(link_author.turn(text)))
        return result
    assert part in ("dev","test")
    if part=="test":
        for size in weak_read.SIZES:
            assert seal.finished(size)
    return [induction.coo(public(r)) for r in load(part)]


def prompts(b,part):
    keys = sorted({x.key for x in bank(part)})
    assert not set(keys).intersection(induction.learned(b)["dictionary"])
    groups = STYLES if part!="links" else ("demonstrated",)
    tests = {}
    for style,task in itertools.product(groups,TASKS):
        pre = prefix(b,task,style)
        tests[style+"-"+task] = [prompt(pre + line(x,task,z)) for x in keys for z in range(2)]
    assert len(set(sum(tests.values(),[])))==2*len(keys)*len(tests)
    return keys, tests


def registration():
    return dict(code={n:identity("revisit/"+n+".py") for n in
                      ("rival_tables","induction","weak_read","relative_amount","engine","fusion",
                       "link_author","link_diverse","policy","record")},
                chat=identity("drsi/chat.py"), learner=weak_read.registered(),
                corpus=identity(str(link_diverse.ROOT/"corpus.json")),
                check=identity(str(link_diverse.ROOT/"audited.json")),
                demonstrations={str(b):[checksum(prefix(b,task,mode))
                                        for task,mode in itertools.product(TASKS,STYLES)]
                                for b in weak_read.SIZES},
                sizes=list(weak_read.SIZES), conditions=["links","dev","test"], tasks=list(TASKS),
                formula="verified if logit margin for first claim exceeds opposite-claim margin",
                account="rank-joint after gate", anchor="demonstrated-verify",
                reference="demonstrated-choose", quality="supplemental after related development observations",
                batch=BATCH, dtype="bfloat16", backend="transformers CPU SDPA", pad=128, max_length=LIMIT)


def registered():
    r = seal.read(ROOT/"scope.json")
    assert r == registration()
    return checksum(r)


def readout(scores):
    assert len(scores)==2 and all(len(row)==2 for row in scores)
    d = [a-b for a,b in scores]
    assert all(math.isfinite(x) for x in d)
    # Ties favor the in-order mapping in local coordinates.
    return dict(first=int(d[0]<0),second=int(d[1]>0),paired=int(d[0]<d[1]),
                tie=int(d[0]==d[1]),agreement=int((d[0]<0)==(d[1]>0)))


def output(b,part):
    return ROOT/part/f"readings-{b}.json"


def stage(b,part):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert b in weak_read.SIZES
    start = time.monotonic()
    sig = registered()
    keys, tests = prompts(b,part)
    stamp = dict(registration=sig,size=b,split=part,questions=checksum(tests),records=checksum(keys))
    f = output(b,part)
    if f.exists():
        assert seal.read(f)["stamp"]==stamp
        print("Already verified",part,b)
        return
    from transformers import AutoModelForCausalLM,AutoTokenizer
    import torch
    torch.set_num_threads(CPUS)
    assert not torch.cuda.is_available()
    seal.attest(b)
    tok = AutoTokenizer.from_pretrained(MODELS[b],padding_side="left",local_files_only=True)
    ids = [tok.convert_tokens_to_ids(t) for t in OPTIONS]
    assert all(tok.encode(t,add_special_tokens=False)==[i] for t,i in zip(OPTIONS,ids,strict=True))
    model = AutoModelForCausalLM.from_pretrained(MODELS[b],dtype=torch.bfloat16,local_files_only=True,
                                                attn_implementation="sdpa").eval()
    assert all(x.device.type=="cpu" for x in model.parameters())
    ready = time.monotonic()
    scores = {}
    lengths = {}
    for style, queries in tests.items():
        batches = {}
        times = []
        lengths[style] = [len(z) for z in tok(queries, add_special_tokens=False)["input_ids"]]
        assert max(lengths[style])<=LIMIT
        for j,n in enumerate(lengths[style]):
            cap = 128*((n+127)//128)
            batches.setdefault(cap,[]).append(j)
        allscores = [None]*len(queries)
        for cap, positions in sorted(batches.items()):
            for i in range(0,len(positions),BATCH):
                block = positions[i:i+BATCH]
                binary = tok([queries[j] for j in block],padding="max_length",max_length=cap,
                             return_tensors="pt",add_special_tokens=False)
                assert binary["input_ids"].shape==(len(block),cap)
                assert binary["attention_mask"].sum(1).tolist()==[lengths[style][j] for j in block]
                mt = time.monotonic()
                with torch.inference_mode():
                    values = model(**binary,logits_to_keep=1,use_cache=False).logits[:,0,ids].float().tolist()
                times.append(time.monotonic()-mt)
                for j,v in zip(block,values,strict=True):
                    allscores[j]=v
                if len(times)%16==0:
                    print(part,b,style,len(times),sum(z is not None for z in allscores),round(sum(times),3),flush=True)
        assert all(x is not None for x in allscores)
        for t in range(0,len(queries),2):
            readout(allscores[t:t+2])
        scores[style] = dict(values=allscores,times=times)
        print("Complete",part,b,style,len(queries),sum(lengths[style]),round(sum(times),3),flush=True)
    seal.commit(f,dict(stamp=stamp,load=ready-start,seconds=time.monotonic()-start,columns=scores,tokens=lengths))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("register","dev","test","links"))
    parser.add_argument("b",nargs="?",type=int,choices=weak_read.SIZES)
    a = parser.parse_args()
    if a.part=="register":
        if not (ROOT/"scope.json").exists():
            assert not any((seal.ROOT/f"seal-{b}.json").exists() for b in weak_read.SIZES)
        seal.commit(ROOT/"scope.json",registration())
        print(registered())
    else:
        stage(a.b,a.part)
