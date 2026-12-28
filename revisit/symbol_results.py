"""Side-by-side tests for a change of order and a change in evidence.

One held-out source supplies all versions of a 4 by 16 rectangle. Duplicates
within that rectangle receive no additional weight for uncertainty estimates.
"""
import argparse
import math
import numpy as np

from . import symbol_forward as forward, symbol_cases as keys, seal, policy
from . import local_vote, heuristics
from .engine import checksum, identity
from .record import public, read

ROOT=keys.ROOT/"assessment"
ARMS=("turn","set","endpoints","manual","path","local","three")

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



def window(b):
    case=local_vote.Cases.init(b,"test")
    fit=local_vote.Cases.init(b,"fit")
    gram=local_vote.Features.build(case,fit)
    expected=seal.read(local_vote.ROOT/"test"/f"{b}.json")["rows"]["constant-joint"]
    indices=[i for i,row in enumerate(case.block.rows)if row["level"]==2]
    assert [case.block.rows[i]for i in indices]==keys.selected()
    samples=[]
    for t,ref in zip(keys.SEEDS,expected,strict=True):
        state=seal.read(local_vote.filename(b,"constant","joint",t))
        assert state["accepted"]
        act,_,_=gram.predict(state)
        assert checksum(list(act))==ref["approved"]["actions"]
        obs=case.block.obs
        samples.append([obs[i].legal.index(act[i])^obs[i].switch for i in indices])
    return np.array(samples,dtype=np.int8)


def record(b,values,marks,smoke=False):
    rows=keys.selected()[:marks.shape[-1]]
    pairs=keys.fit.configs(b)
    feats=keys.features(b)
    n=len(rows)
    assert n%4==0 and marks.shape==(3,n)
    choices=np.empty((len(ARMS),3,n,16,2),dtype=np.int8)
    target=np.empty((n,16,2),dtype=np.int8)
    wrong=np.empty((len(ARMS),3,n,16),dtype=np.int8)
    for i,row in enumerate(rows):
        original=public(row)
        anchor=keys.independent(original)
        actual=anchor^row["world"]
        for j,op in enumerate(keys.OPS):
            a,d,u,v=op
            turn=keys.altered(original,row["variant"],op)
            e=read(turn)
            y=anchor^u^v
            assert y==keys.independent(turn)
            new_object=y^actual
            assert new_object==row["world"]^u^v
            target[i,j]=[y,actual]
            col={}
            for axis,view in feats:
                q=policy.query(turn,axis,view)
                col[axis,view]=q.value(values[q.text])
            for seed,pair in enumerate(pairs):
                for k,config in enumerate(pair):
                    signs=policy.evidence(turn,col,config)
                    bits=[int(x<0)for x in signs]
                    choices[k,seed,i,j]=bits
                    if smoke:
                        p=policy.render(turn,col,config)
                        assert p==e.legal()[bits[0]^bits[1]]
            local=[col["key",v]for v in policy.SYMMETRIC[0]]
            endpoint=e.marker_order("key")[0]^e.item_order()[0]^1
            rules=[endpoint,heuristics.mechanical(e),keys.chain.resolve(e),
                   int(local[0]<0),int((math.fsum(local)or local[0])<0)]
            assert rules[2]==y and rules[0]==anchor^a^d
            choices[2:,:,i,j,0]=np.array(rules)[:,None]
            choices[2:,:,i,j,1]=marks[:,i]
            z=choices[:,:,i,j,0]^choices[:,:,i,j,1]
            wrong[:,:,i,j]=(z!=new_object)&(np.array(e.status)[z]>0)
    assert np.isin(choices,[0,1]).all()
    return choices,target,wrong


def compress(data,target,wrong):
    k,a=np.moveaxis(data,-1,0)
    truth=target[:,:,0]^target[:,:,1]
    ok=(k^a)==truth
    # source, intervention, within-source wording and world
    def split(z):
        return z.reshape(len(ARMS),3,-1,4,16).swapaxes(-1,-2)
    hits=split(ok)
    joint=hits.all(-1)
    neither=[i for i,(p,q,u,v)in enumerate(keys.OPS)if not (u or v)]
    one=[i for i in neither if sum(keys.OPS[i][:2])==1]
    same=[i for i,(_,_,u,v)in enumerate(keys.OPS)if u==v]
    assert len(one)==2 and len(same)==8
    def both_ways(bits,p):
        return ((bits!=bits[...,np.arange(16)^p])if p in (1,2) else (bits==bits[...,np.arange(16)^p])).all(-1)
    obj=k^a
    def criteria(p,q):
        valid=both_ways(obj,p)&both_ways(obj,q)
        return valid.reshape(len(ARMS),3,-1,4).all(-1)
    stable=criteria(4,8)
    flipped=criteria(1,2)
    full=joint.all(-1)
    assert np.all((flipped&stable)|(~full))
    assert not np.any(full[2]) and np.all(stable[4]) and np.all(flipped[4])
    assert np.array_equal(joint[4,:,:,0],full[4])
    assert np.array_equal(np.sum(ok[2],axis=2),np.full((3,ok.shape[2]),8))
    measures=dict(key=split(k==target[:,:,0]).mean(-1),event=split(a==target[:,:,1]).mean(-1),
                  first=hits.mean(-1),joint=joint,wrong_close=split(wrong).mean(-1))
    out={}
    for i,name in enumerate(ARMS):
        values={v:z[i].mean((0,1)).tolist()for v,z in measures.items()}
        values.update(average=joint[i].mean().item(),one_order=joint[i][...,one].mean().item(),
            complete_stable=joint[i][...,same].all(-1).mean().item(),all_correct=full[i].mean().item(),
            both_flips=flipped[i].mean().item(),both_stable=stable[i].mean().item(),
            all_seeds=full[i].sum(-1).tolist())
        out[name]=values
    diff=joint[1].astype(float)-joint[0]
    change=diff[...,one].mean(-1)-diff[...,0]
    return out,dict(gap=diff[...,0].tolist(),delta=change.tolist())

def run(b):
    values,meta=consume(b)
    marks=window(b)
    y,z,w=record(b,values,marks)
    table,score=compress(y,z,w)
    obj=dict(inputs=meta,design=checksum(seal.read(keys.SPEC)),code=identity(__file__),table=table,score=score,
             sources=[r["source"]for r in keys.selected()[::4]],observed=y.tolist(),targets=z.tolist(),unsupported=w.tolist())
    seal.commit(ROOT/f"{b}.json",obj)
    print("Recorded",b,checksum(obj),flush=True)


def report():
    from .key_effects import joint
    plan=seal.read(keys.SPEC)
    assert checksum(keys.design())==checksum({k:v for k,v in plan.items()if k not in ("passed","jobs","vocabulary")})
    doc=dict(design=checksum(plan),code=identity(__file__),provenance={},table={})
    columns={}
    ids=[r["source"]for r in keys.selected()[::4]]
    for b in keys.SIZES:
        d=seal.read(ROOT/f"{b}.json")
        assert d["sources"]==ids and d["code"]==doc["code"]and d["design"]==doc["design"]
        table,score=compress(*[np.array(d[k],np.int8)for k in ("observed","targets","unsupported")])
        assert table==d["table"]and score==d["score"]
        doc["table"][str(b)]=table
        doc["provenance"][str(b)]=checksum(d)
        for n,x in score.items():
            columns[f"{b}-{n}"]=100*np.mean(x,axis=0)
    doc["grouped"]=joint(columns,ids,plan["seed"])
    assert doc["grouped"]["samples"]==plan["n"] and doc["grouped"]["count"]==4
    seal.commit(ROOT/(checksum(doc)+".json"),doc)
    print("Final estimates",checksum(doc),flush=True)


def check(b):
    marks=window(b)[:,:32]
    texts=[policy.query(keys.altered(public(r),r["variant"],op),*pair).text for r in keys.selected()[:32]
           for op in keys.OPS for pair in keys.features(b)]
    rng=np.random.default_rng(4131)
    values=dict(zip(texts,rng.normal(size=(len(texts),2)),strict=True))
    y,z,w=record(b,values,marks,smoke=True)
    results,scores=compress(y,z,w)
    for t in range(3):
        for m,arm in enumerate(ARMS):
            complete=0
            for s in range(8):
                ok=True
                for j in range(16):
                    for i in range(4*s,4*s+4):
                        bits=y[m,t,i,j]
                        truth=z[i,j]
                        correct=int(bits.sum())%2==int(truth.sum())%2
                        assert not (correct and w[m,t,i,j])
                        ok=ok and correct
                complete+=int(ok)
            assert complete==results[arm]["all_seeds"][t]
    print("Verified",b,"full rectangle, direct renderer, scalar successes and joint estimands",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("check","4","8","combine"))
    arg=parser.parse_args().action
    if arg=="check":
        for b in keys.SIZES:check(b)
    elif arg=="combine":report()
    else:run(int(arg))
