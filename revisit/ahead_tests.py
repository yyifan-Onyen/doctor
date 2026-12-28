"""CPU checks on synthetic scores. Does not fit or run a ShARC LM."""
from dataclasses import replace
from itertools import product

import numpy as np

from . import ahead as a, ahead_plan as plan, sharc as d
from .engine import checksum, prompt


def law():
    tables = np.eye(16).reshape(16,4,4)
    example = np.array([[.3,.25,.15,0.],[.01,.05,.07,0.],[0.,.13,.04,0.],[0.,0.,0.,0.]])
    examples = np.random.default_rng(9211).dirichlet([.3]*16,2500).reshape(-1,4,4)
    x = np.concatenate((tables,example[None],examples),axis=0)
    mean,gain,tv,change = a.utility(x)
    # Sum loss on the joint distribution, without computing marginal maxima.
    left,right = np.indices((4,4))
    masks = [(left==u).astype(int)+(right==v) for u,v in product(range(4),repeat=2)]
    policies = np.einsum("ijk,ljk->il",x,np.stack(masks))/2.
    target = policies.max(1)-policies[:,[0,5,10,15]].max(1)
    np.testing.assert_allclose(target,gain,atol=1.e-13)
    np.testing.assert_allclose(gain[:16],change[:16]/2.)
    assert np.all(np.isfinite(mean))
    np.testing.assert_allclose(a.utility(x.transpose(0,2,1))[1],gain,atol=1.e-13)
    # Uniform joint has many off-diagonal outcomes and no value.
    z = a.utility(np.full((1,4,4),1/16))
    assert z[1][0]==0. and z[2][0]==0. and z[3][0]==.75
    print("payoff",len(x),round(float(gain.mean()),5),round(float(tv.mean()),5))


def inputs():
    from transformers import AutoTokenizer
    rows = d.public("dev")[:31]
    sample = replace(rows[0],rule="ab "*2100)
    turns = list(rows)+[sample,rows[0]]
    batch = [dict(text="Do   you dance today?",finish="stop") for _ in turns]
    for i,v in enumerate(("", "<|fake|>", "<think>no")):
        batch[i+1]["text"] = v
    batch[4]["finish"]="length"
    for b in d.SIZES:
        tok = AutoTokenizer.from_pretrained(a.serve.MODELS[b], local_files_only=True)
        data, report = a.serve.arrange(b,turns,batch)
        assert report["too_long"] == 1 and report["invalid"] == 4
        for name,(texts,indices,count) in data.items():
            assert indices[0]==indices[-1]>=0 and indices[1:5]==[-1]*4
            assert len(set(texts))==len(texts)==len(count)
            for q,c in zip(texts,count,strict=True):
                assert c==len(tok.encode(prompt(q), add_special_tokens=False))
            assert ("Do you dance today?" in texts[0]) == (name=="proposed")
        print("tokens",b,report,checksum(data))


def code():
    rng=np.random.default_rng(99)
    z = rng.normal(size=(3,100,24))
    keep = np.arange(100)%5!=0
    f,g = a.measure(z,keep)
    z[:,:,:8] += 3.
    other,new = a.measure(z,keep)
    assert (new["complete"][keep]<g["complete"][keep]).all()
    np.testing.assert_equal(new["gain"],g["gain"])
    for block in f.values():
        for x in block.values():
            assert not np.any(x[~keep])
    assert np.array_equal(other["gain"]["gain"],f["gain"]["gain"])
    assert np.allclose(other["mean"]["mean"].sum(1),0.)
    for function in (lambda:plan.pinned(),lambda:a.serve.inputs(4,"test")):
        try:
            function()
        except PermissionError:
            pass
        else:
            raise AssertionError("unsealed data")


if __name__=="__main__":
    law()
    code()
    inputs()
    print("spec",checksum(plan.spec()))
