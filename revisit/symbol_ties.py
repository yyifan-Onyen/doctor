"""An exact tie and vocabulary check for the eight distinct normalized keys.

This diagnostic leaves the accepted decisions and all registered results
intact.  The original scores are used to evaluate both tie conventions.
Separately, run a CPU float32 forward pass for all local questions on a
specified list of single-token symbol pairs, keeping each orientation fixed.
"""
import argparse
import math
import os
from pathlib import Path
import re
import time

import numpy as np

from . import symbol_cases as keys, symbol_results as report, symbol_support as support
from . import policy, seal
from .engine import MODELS, checksum, identity, prompt
from .record import public

ROOT = keys.ROOT / "tie-audit"
PAIRS = ("star ring", "square circle", "dot line", "heart cross", "triangle diamond",
         "flag bell", "crown moon", "tree leaf", "sun cloud", "flower wave",
         "bird fish", "ship plane", "cat dog", "lock shield", "house boat",
         "book pen", "spoon fork")
VIEWS = policy.SYMMETRIC[0]
SPEC = ROOT / "design.json"


def inventory():
    # The first two turns suffice to enumerate the normalized wordings.
    out = {}
    for row in keys.selected()[:2]:
        t = public(row)
        for op in keys.OPS:
            new = keys.altered(t, row["variant"], op)
            answer = keys.independent(new)
            triple = []
            for v in VIEWS:
                q = policy.query(new, "key", v)
                triple.append((q.text, answer ^ int(q.orient < 0)))
            sig = checksum([checksum(x) for x,y in triple])
            assert out.setdefault(sig, triple) == triple
    assert len(out) == 8
    assert len({x for t in out.values() for x,y in t}) == 24
    for i in range(3):
        assert sum(triple[i][1] for triple in out.values()) == 4
    return out


def expand():
    unique = inventory()
    out = {}
    for nouns in PAIRS:
        mapping = dict(zip(PAIRS[0].split(), nouns.split(), strict=True))
        def convert(text):
            s,n = re.subn(r"\b(star|ring)\b", lambda m:mapping[m[0]], text)
            assert n == 4
            return s
        out[nouns] = [[convert(x) for x,y in triple] for triple in unique.values()]
    all_texts = [x for t in out.values() for trip in t for x in trip]
    assert len(set(all_texts)) == len(PAIRS)*24
    return out

def measure(b, packed):
    """Reconstruct every decision for all eight patterns, comparing count and trajectory."""
    saved = seal.read(report.ROOT/f"{b}.json")
    signals = np.array(saved["observed"], dtype=np.int8)
    target = np.array(saved["targets"], dtype=np.int8)
    event = signals[report.ARMS.index("path"),:,:,:,1]
    variants = inventory()
    classes = list(variants)
    assert len(packed) == 8
    margins = np.asarray(packed, float)
    assert margins.shape == (8,3) and np.isfinite(margins).all()
    out = {}
    sign = np.array([[1 - 2*y for x,y in t] for t in variants.values()])
    assert np.all(sign[:,0]==-sign[:,1]) and np.all(sign[:,1]==sign[:,2])
    code = []
    for row in keys.selected()[:2]:
        t = public(row)
        for op in keys.OPS:
            changed = keys.altered(t, row["variant"], op)
            code.append(classes.index(checksum([checksum(policy.query(changed,"key",v).text)
                                                for v in VIEWS])))
    # Labels are encoded relative to the displayed choice order. Check the
    # collapse to 2 x 16 settings independently in indices() before relying on it.
    for tie, label in ((1,"first"),(-1,"second")):
        value = np.array([[math.tanh(x/2) if x else tie*1.e-12 for x in m] for m in margins])
        val = sign * value
        total = np.array([math.fsum(vec) or vec[0] for vec in val])
        stats = {}
        for k,col in (("local",val[:,0]),("three",total)):
            mismatch = (col<0)[np.array(code).reshape(2,16)]
            errors = np.tile(mismatch,(512,1))
            key_bit = target[None,:,:,0] ^ errors[None,:,:]
            valid = (key_bit ^ event) == (target[:,:,0] ^ target[:,:,1])
            joint = valid.reshape(3,256,4,16).all(2)
            stats[k] = dict(prompt_hits=int(sum(col>0)), key_errors=int(errors.sum()),
                         mean=float(joint.mean()), full=joint.all(-1).sum(-1).tolist(),
                         first=joint[:,:,0].sum(-1).tolist(), accuracy=float(valid.mean()))
        out[label] = stats
    out["per_view"] = dict(hits=((margins*sign)>0).sum(0).tolist(),
                           ties=(margins==0.).sum(0).tolist())
    return out


def indices():
    base = list(inventory())
    codes = []
    for row in keys.selected():
        t = public(row)
        group = []
        for op in keys.OPS:
            changed = keys.altered(t, row["variant"], op)
            group.append(base.index(checksum([checksum(policy.query(changed,"key",v).text) for v in VIEWS])))
        codes.append(group)
    # Some source instantiations may invert both world variables. Confirm.
    assert codes == codes[:2]*512
    assert np.bincount(np.ravel(codes)).tolist()==[2048]*8
    return checksum(codes)


def original(b):
    values, receipt = report.consume(b)
    result = seal.read(report.ROOT/f"{b}.json")
    assert result["inputs"]==receipt
    cards=[seal.read(f) for f in (keys.ROOT/"support").glob(f"{b}-*.json")]
    assert len(cards)==1 and cards[0]["scores"]==checksum(result)
    card=cards[0]
    assert card["verification"]==identity(support.__file__)
    assert set(card["counts"])==set(inventory()) and set(card["counts"].values())=={2048}
    margins = [[values[x][0]-values[x][1] for x,y in t] for t in inventory().values()]
    stats = measure(b,margins)
    for name,metric in (("single","local"),("pooled","three")):
        checks = stats["first"][metric]
        target = result["table"][metric]
        assert card["stats"][name]["correct"]==checks["prompt_hits"]
        assert checks["full"]==target["all_seeds"]
        assert abs(checks["mean"]-target["average"])<1e-12
        assert abs(checks["accuracy"]-np.mean(target["first"]))<1e-12
        assert abs(sum(checks["first"])/768 - target["joint"][0])<1e-12
    return dict(scores=checksum(result),support=checksum(card),margins=margins,results=stats)

def design():
    return dict(objective="describe accuracy on eight collapsed keys under second-choice ties, "
                  "and using one CPU fp32 pass per local prompt with sixteen other symbol pairs. "
                  "Pair inventory fixed before those scores, after observing original results. "
                  "All names start with a consonant, all one token, purposive list, no population test.",
                cpu="torch float32, no padding, one forward pass per length within each pair",
                code=identity(__file__), notebook=identity(support.__file__), labels=checksum(inventory()),
                questions=checksum(expand()), pairs=PAIRS, columns=VIEWS, version=checksum(seal.read(keys.SPEC)),
                prior={str(b):checksum(seal.read(report.ROOT/f"{b}.json")) for b in keys.SIZES})


def plan():
    item = seal.read(SPEC)
    assert checksum(item)==checksum(design())
    return checksum(item)


def tokenize(b):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODELS[b],local_files_only=True)
    labels=[tok.encode(c,add_special_tokens=False)for c in "AB"]
    assert len(set(labels[0]+labels[1]))==2 and all(len(t)==1 for t in labels)
    ids={}
    sizes=[]
    names=" ".join(PAIRS).split()
    assert len(names)==len(set(names))
    assert all(len(tok.encode(" "+w,add_special_tokens=False))==1 for w in names)
    for k,questions in expand().items():
        texts=[prompt(x) for q in questions for x in q]
        idx=tok(texts,add_special_tokens=False,padding=False,return_attention_mask=False)["input_ids"]
        sizes.append([len(a) for a in idx])
        assert sizes[-1]==sizes[0] and len(idx)==24
        for j in (0,12):
            for v in range(3):
                assert len({tuple(sorted(idx[i])) for i in range(j+v,j+12,3)})==1
        ids[k]=idx
    return [z[0]for z in labels],ids


def test():
    for b in keys.SIZES:
        labels,ids=tokenize(b)
        print(b,len(ids),labels,checksum(ids),flush=True)
    print("index",indices(),flush=True)


def forward(b):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert torch.get_num_threads()<=8
    tag=plan()
    labels,ids=tokenize(b)
    assert seal.checkpoint(MODELS[b])==seal.read(seal.ROOT/f"checkpoint-{b}.json")
    details=dict(study=tag,weights=identity(seal.ROOT/f"checkpoint-{b}.json"),
                 runtime=[str(torch.__version__),str(transformers.__version__)],
                 device="cpu",dtype="float32",threads=torch.get_num_threads(),size=b,
                 inputs=checksum(ids),labels=labels)
    model=AutoModelForCausalLM.from_pretrained(MODELS[b],local_files_only=True,dtype=torch.float32,
                                               attn_implementation="sdpa",device_map={"":"cpu"})
    model.eval()
    assert all(p.dtype==torch.float32 and p.device.type=="cpu" for p in model.parameters())
    start=time.monotonic()
    proofs=[]
    with torch.inference_mode():
        for j,(tag,input_ids) in enumerate(ids.items()):
            f=ROOT/f"cpu{b}"/f"{j:02d}.json"
            if not f.exists():
                scores=np.full((24,2),np.nan)
                for n in sorted(set(map(len,input_ids))):
                    ix=[i for i,ts in enumerate(input_ids) if len(ts)==n]
                    q=torch.tensor([input_ids[i] for i in ix],dtype=torch.long)
                    raw=model(q,use_cache=False,logits_to_keep=1).logits[:,0,labels]
                    assert raw.shape==(len(ix),2)
                    scores[ix]=raw.numpy()
                assert np.isfinite(scores).all()
                seal.commit(f,dict(name=tag,metadata=details,output=scores.tolist()))
            row=seal.read(f)
            assert row["metadata"]==details and row["name"]==tag
            proofs.append(checksum(row))
            print(b,j,tag,round(time.monotonic()-start,2),flush=True)
    seal.commit(ROOT/f"cpu{b}"/"receipt.json",dict(header=details,files=proofs))
    print("Finished",b,checksum(proofs))


def score(b):
    info=seal.read(ROOT/f"cpu{b}"/"receipt.json")
    assert info["header"]["study"]==plan()
    rows={}
    for j,name in enumerate(PAIRS):
        row=seal.read(ROOT/f"cpu{b}"/f"{j:02d}.json")
        assert row["metadata"]==info["header"] and row["name"]==name
        assert checksum(row)==info["files"][j]
        raw=np.asarray(row["output"]).reshape(8,3,2)
        margin=raw[:,:,0]-raw[:,:,1]
        result=measure(b,margin)
        rows[name]=result
        print(name,result["per_view"],*[result["first"][k]["prompt_hits"] for k in ("local","three")])
    out=dict(size=b,code=identity(__file__),results=rows,cpu=checksum(info))
    seal.commit(ROOT/f"cpu{b}"/"outcomes.json",out)
    print("Verified",b,checksum(out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=("check","fix","original","cpu","score"))
    p.add_argument("b",type=int,choices=keys.SIZES,nargs="?")
    a=p.parse_args()
    if a.task=="check": test()
    elif a.task=="fix":
        test()
        seal.commit(SPEC,design())
        print(plan())
    elif a.task=="original":
        rec=original(a.b)
        print(a.b,rec["results"],flush=True)
        seal.commit(ROOT/f"old{a.b}.json",dict(data=rec,tag=plan()))
        print(checksum(rec))
    elif a.task=="cpu": forward(a.b)
    elif a.task=="score": score(a.b)

