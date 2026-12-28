"""Controlled changes to two binary decisions.

Dimensions of the joint tensor in order are seed, key policy, account policy,
key style read by the first channel, key style read by the second channel,
and independent source. Mixed inputs are diagnostic interventions. They are
never used for the score of a deployable reader.
"""
import argparse
from itertools import product

import numpy as np

from . import key_forward as forward, key_switch as keys, seal, policy
from .engine import checksum, identity, RUN
from .record import public, read, grade

ROOT=keys.ROOT/"assessment"


def consume(b):
    texts,plan=keys.proof(b)
    tok,labels,ids,groups=forward.pack(b,texts)
    meta=forward.stamp(b,plan,texts,labels,ids,groups)
    d=forward.folder(b)
    receipt=seal.read(d/"receipt.json")
    assert checksum(meta)==checksum(seal.read(d/"input.json"))==receipt["inputs"]
    out={}
    files=[]
    for j in range(0,len(groups),forward.GROUP):
        p=d/f"block-{j:04d}.json"
        block=groups[j:j+forward.GROUP]
        files.append(identity(p))
        values=seal.read(p)
        assert values["index"]==checksum(block) and values["plan"]==plan
        for i,z in zip((n for row in block for n in row),values["scores"],strict=True):
            assert len(z)==2 and texts[i] not in out
            out[texts[i]]=z
    assert receipt["chunks"]==files and len(out)==len(texts) and np.isfinite(list(out.values())).all()
    return out,checksum(receipt)


def signals(b,rows,part,lookup):
    scores=[]
    target=[]
    configs=keys.configs(b)
    for row in rows:
        cols=[]
        truth=[]
        for style in keys.STYLES:
            t,bit=keys.change(row,part,style)
            col={}
            for a,v in keys.features(b):
                q=policy.query(t,a,v)
                col[a,v]=q.value(lookup[q.text])
            for valid in read(t).legal():
                assert grade(row,valid)["hit"]==int(row["ids"][valid]%2==row["world"])
            cols.append([[policy.evidence(t,col,c) for c in pair]for pair in configs])
            truth.append([bit,bit^row["world"]])
        assert truth[0]==truth[1]==truth[2]
        target.append(truth[0])
        scores.append(cols)
    return np.array(scores).transpose(2,3,4,1,0)<0,np.array(target,dtype=bool).T


def inherited(b,rows,part):
    t=[public(r)for r in rows]
    cols=policy.read_columns(b,t,part,keys.features(b))
    configs=keys.configs(b)
    out=np.array([[[policy.evidence(r,v,c) for c in pair] for pair in configs]
                  for r,v in zip(t,cols,strict=True)])
    return (out.transpose(1,2,3,0)<0)[:,:,:,None,:]


def cross(pred,rows):
    # Each decoded item determines exactly one permitted action.
    key=pred[:, :, None,0,:,None,:]
    account=pred[:,None,:,1,None,:,:]
    answers=key^account
    hits=answers==np.array([q["world"]for q in rows])
    shape=hits.shape
    return hits.reshape(*shape[:-1],-1,4).all(-1).astype(np.int8),answers


def parts(x):
    # For one setting, compare a single component holding its partner fixed
    # to each of the two stages in turn, then average these comparisons.
    assert x.shape[:3]==(3,2,2)
    first=(x[:,1]-x[:,0]).mean(1)
    second=(x[:,:,1]-x[:,:,0]).mean(1)
    diff=x[:,1,1]-x[:,0,0]
    np.testing.assert_array_equal(first+second,diff)
    return np.stack([diff,first,second])


def baseline(j,b,part):
    assert j.shape[3:5]==(1,1)
    for i,t in enumerate(keys.SEEDS):
        for h,a in enumerate(keys.ARMS):
            v=seal.read(RUN/"analysis"/part/str(b)/f"{a}-{t}.json")["groups"]
            np.testing.assert_array_equal(j[i,h,h,0,0],[e["joint"]for e in v])


def profile(x,level):
    assert x.shape==(3,3,len(level))
    return dict(average=x.mean((1,2)).tolist(),seeds=x.mean(2).tolist(),by_key=[
        x[:,:,level==k].mean((1,2)).tolist()for k in range(4)])


def summary(b,part,all_scores):
    docs=keys.load(part)
    source_ids=[r["source"]for r in docs[::4]]
    level=np.array([r["level"]for r in docs[::4]])
    assert np.all(np.bincount(level)==len(level)//4)
    prev,old_items=cross(inherited(b,docs,part),docs)
    baseline(prev,b,part)
    evidence,truth=signals(b,docs,part,all_scores)
    joints,items=cross(evidence,docs)
    prev=prev[:,:,:,0,0]
    origin=keys.ORIGINAL[part]
    outcome={}
    for k in keys.STYLES:
        z=parts(joints[:,:,:,k,k])
        result=profile(z,level)
        result["cells"]=joints[:,:,:,k,k].mean((0,3)).tolist()
        result["correctness"]=(evidence[:,:,:,k]==truth).mean((0,3)).tolist()
        # Counterfactual: let each policy's two channels see different versions of the key.
        opposed=np.stack([[parts(joints[:,:,:,a,d])[0]for d in (origin,k)]for a in (origin,k)])
        components=parts(opposed.transpose(2,0,1,3))
        result["wording"]=profile(components,level)
        outcome[str(k)]=result
    movement=[int((items[:,j,j,origin,origin]!=old_items[:,j,j,0,0]).sum())for j in [0,1]]
    return dict(ids=source_ids,level=level.tolist(),raw=profile(parts(prev),level),disagreements=movement,
                denominator=len(docs)*3,conditions=outcome,flags=joints.tolist(),prior=prev.tolist())

def assess(b):
    scores,stamp=consume(b)
    doc=dict(plan=checksum(seal.read(keys.SPEC)),received=stamp,code=identity(__file__),size=b,part={})
    for part in keys.ORIGINAL:
        result=summary(b,part,scores)
        doc["part"][part]=result
        print(b,part,"original",result["raw"]["average"],"changed",result["disagreements"],flush=True)
        for style,z in result["conditions"].items():
            print(style,z["average"],z["wording"]["average"],flush=True)
    seal.commit(ROOT/f"{b}.json",doc)
    print("signed",b,checksum(doc),flush=True)


def check():
    rng=np.random.default_rng(1946)
    for b in keys.SIZES:
        rows=keys.load("dev")[:48]
        texts=[policy.query(keys.change(r,"dev",s)[0],*f).text
               for s in keys.STYLES for r in rows for f in keys.features(b)]
        scores={p:pair for p,pair in zip(texts,rng.normal(size=(len(texts),2)),strict=True)}
        values,bits=signals(b,rows,"dev",scores)
        j,items=cross(values,rows)
        assert j.shape==(3,2,2,3,3,12) and bits.shape==(2,48)
        for f,h in product(keys.STYLES,repeat=2):
            out=parts(j[:,:,:,f,h])
            assert out.shape==(3,3,12)
            for a,row in enumerate(rows):
                t=public(row)
                cols={}
                for axis,view in keys.features(b):
                    turn,_=keys.change(row,"dev",f if axis=="key" else h)
                    q=policy.query(turn,axis,view)
                    cols[axis,view]=q.value(scores[q.text])
                for r,pair in enumerate(keys.configs(b)):
                    for u,v in product((0,1),repeat=2):
                        action=policy.render(t,cols,(pair[u][0],pair[v][1]))
                        assert items[r,u,v,f,h,a]==row["ids"][action]%2
        print("Validated controlled readouts",b,items.size,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("4","8","check"))
    opt=parser.parse_args().mode
    if opt=="check":check()
    else:assess(int(opt))

