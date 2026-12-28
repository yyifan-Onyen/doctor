"""Verify the indirect-key stress test in the original option coordinates."""
from argparse import ArgumentParser
from dataclasses import replace

import numpy as np

from . import aggregate, efficient, local_vote, policy, seal, symbol_cases as test, symbol_results as results
from .engine import checksum, identity
from .record import public, read, grade

SPEC="07bd1cdcd991ce079bb31b3075fc9f3e2981816563dc528cce1014c40e12d41a"


def controls():
    plan=seal.read(test.SPEC)
    assert checksum(plan)==SPEC and test.audit()==plan["passed"]
    # Any three nonzero mock scores suffice here: check the exact inputs
    # to each score call and the deterministic features of each observation.
    views=efficient.VIEWS
    m={("account",v):a for v,a in zip(views,[.3,-.6,.8],strict=True)}
    n=0
    assert tuple(views)==tuple(aggregate.VIEWS)
    for r in test.selected():
        t=public(r)
        def state(x):
            e=read(x)
            score_inputs=[policy.query(x,"account",v)for v in views]
            features=local_vote.words(e.account,e.marks)
            fields=replace(efficient.observe(x,m),switch=None)
            return (score_inputs,features,fields,e.marker_order("account"))
        origin=state(t)
        for op in test.OPS:
            assert origin==state(test.altered(t,r["variant"],op))
            n+=1
    assert n==16384
    note=dict(design=SPEC,n=n,code=identity(__file__),features=identity(local_vote.__file__),
              observations=identity(efficient.__file__),views=views)
    seal.commit(test.ROOT/"check"/(checksum(note)+".json"),note)
    print("Account, scores, positions and linguistic cues held fixed:",n,checksum(note),flush=True)


def stored(b):
    d=seal.read(results.ROOT/f"{b}.json")
    assert d["design"]==SPEC and d["code"]==identity(results.__file__)
    y=np.array(d["observed"],dtype=np.int8)
    w=np.array(d["unsupported"],dtype=np.int8)
    h=np.zeros_like(w)
    seen={}
    rows=test.selected()
    for i,r in enumerate(rows):
        t=public(r)
        e=read(t)
        for j,op in enumerate(test.OPS):
            new=test.altered(t,r["variant"],op)
            a=read(new)
            alter=int(test.independent(new)!=test.independent(t))
            row=rows[i^2] if alter else r
            assert a.legal()==e.legal()
            sign=y[:,:,i,j]
            assert np.array_equal(sign,seen.setdefault(new,sign))
            for arm in range(len(results.ARMS)):
                for seed in range(3):
                    key,account=sign[arm,seed]
                    which=0 if key==account else 1
                    act=a.legal()[which]
                    result=grade(row,act)
                    assert result["unsupported"]==w[arm,seed,i,j]
                    h[arm,seed,i,j]=result["hit"]
    assert len(seen)==12352
    for i,name in enumerate(results.ARMS):
        t=d["table"][name]
        z=h[i].reshape(3,256,4,16)
        np.testing.assert_array_equal(t["first"],z.mean((0,1,2)))
        np.testing.assert_array_equal(t["joint"],z.min(2).mean((0,1)))
        np.testing.assert_array_equal(t["all_seeds"],z.min((2,3)).sum(1))
    note=dict(design=SPEC,record=checksum(d),code=identity(__file__),calls=h.size,by_choice=checksum(h.tolist()))
    seal.commit(test.ROOT/"check"/(checksum(note)+".json"),note)
    print("Verified actions, duplicates, unsupported decisions and complete sets",b,h.size,checksum(note))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("mode",choices=["controls","4","8"])
    a=cli.parse_args().mode
    if a=="controls":controls()
    else:stored(int(a))
