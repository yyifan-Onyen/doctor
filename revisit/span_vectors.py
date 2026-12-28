"""Static signed context features from frozen input embeddings.

Every candidate uses the same tokenization of the unlabelled account.
A span never crosses a second mark. Opposite directions are separate.
A lexical control changes only the geometry of the vocabulary.
"""
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re

import numpy as np
from scipy import sparse

from .engine import MODELS

TOKENS = re.compile(r"[a-z]+|[0-9]+|[^\w\s]")
PENALTY = {".": 8, ";": 6, "?": 8, "!": 8, ",": 2, "—": 4}
WINDOW = 10


def segments(body, marks):
    tokens = TOKENS.findall(body.casefold())
    assert len(marks) == 2 and len(set(marks)) == 2 and all(tokens.count(m)==1 for m in marks)
    effects = []
    for orientation in (-1,1):
        counts = {}
        for k,mark in enumerate(marks):
            origin=tokens.index(mark)
            weight = {}
            distance = 0
            for u in range(1,WINDOW+1):
                j=origin+u*orientation
                if j<0 or j>=len(tokens) or tokens[j] in marks:
                    break
                word=tokens[j]
                distance+=PENALTY.get(word,1)
                if not word[0].isalnum():
                    continue
                word=word if not word.isnumeric() else "#"
                weight[word]=weight.get(word,0.)+1/math.sqrt(distance)
            for word,value in weight.items():
                counts[word]=counts.get(word,0.)+(1-2*k)*value
        effects.append({w:v for w,v in counts.items() if v})
    return effects


def source(b):
    root=Path(MODELS[b])
    layer="model.embed_tokens.weight"
    index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    return root/index[layer],layer,root/"tokenizer.json"


class Vectors:
    def __init__(self,b):
        assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
        from tokenizers import Tokenizer
        from safetensors import safe_open
        import torch
        torch.set_num_threads(1)
        assert not torch.cuda.is_available()
        weight,layer,tok=source(b)
        self.tokenizer=Tokenizer.from_file(str(tok))
        with safe_open(str(weight),framework="pt",device="cpu") as f:
            self.matrix=f.get_tensor(layer)
            assert self.matrix.device.type=="cpu" and self.matrix.shape[1] in (2560,4096)

    @lru_cache(maxsize=24000)
    def word(self,x):
        ids=self.tokenizer.encode(" "+x,add_special_tokens=False).ids
        assert len(ids)>0
        v=self.matrix[ids].float().numpy().mean(axis=0,dtype=np.float64)
        n=np.linalg.norm(v)
        assert n>0 and np.isfinite(v).all()
        return v/n


def features(segments_):
    names={}
    d,j,o=[],[],[0]
    for row in segments_:
        for w,v in row.items():
            j.append(names.setdefault(w,len(names)))
            d.append(v)
        o.append(len(j))
    return sparse.csr_matrix((d,j,o),shape=(len(o)-1,len(names)),dtype=float),list(names)


def grams(vectors,train,others):
    n=len(train)
    lex,semantic=None,None
    for channel in range(2):
        x,names=features([r[channel] for r in train+others])
        bank=np.stack([vectors.word(w) for w in names])
        v=x@bank
        norm2=lambda z:np.maximum(1.e-18,z)
        mass=np.sqrt(norm2(np.asarray(x.power(2).sum(axis=1)).ravel()))
        u=x.multiply((1/mass)[:,None]).tocsr()
        v/=np.sqrt(norm2(np.einsum("ij,ij->i",v,v)))[:,None]
        hard=(u[n:]@u[:n].T).toarray()
        soft=v[n:]@v[:n].T
        lex=hard if lex is None else lex+hard
        semantic=soft if semantic is None else semantic+soft
    assert np.max(np.abs(lex))<2.00001 and np.max(np.abs(semantic))<2.00001
    return lex/2,semantic/2


def test():
    from .record import read, public
    from .make import load
    examples=[read(public(x)) for x in load("fit")[::8]]
    fs=[segments(x.account,x.marks) for x in examples]
    gs=[segments(x.account,x.marks[::-1]) for x in examples]
    for direct,opposite in zip(fs,gs,strict=True):
        for a,b in zip(direct,opposite,strict=True):
            assert a=={k:-v for k,v in b.items()}
    for size in (4,8):
        vectors=Vectors(size)
        for mat in grams(vectors,fs,fs+gs):
            h,k=np.split(mat,2)
            assert np.allclose(h,-k,atol=1.e-9) and np.min(np.linalg.eigvalsh(h))>=-1.e-8
            print(size,len(h),np.linalg.matrix_rank(h))


if __name__=="__main__":
    test()
