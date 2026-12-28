"""From a partially specified rule to the set of possible answers.

All questions are functions of a single ShARC Turn. No outcome, dialogue
tree, other example or source address is available when constructing them.
The order of the action list is counterbalanced within a turn.
"""
from functools import lru_cache
import numpy as np
from scipy.special import expit

from . import sharc as data, sharc_code as code
from .engine import checksum

ROOT=data.ROOT/"possibility"
READERS=("4","8","oss120")
ACTIONS=(
    "Answer the original question Yes.",
    "Answer the original question No.",
    "Ask a follow-up. Missing information can change the answer.",
    "The excerpt does not address the original question."
)
FEASIBLE=("The proposed answer is possible.","The proposed answer is impossible.")
INSTRUCTIONS=(
    "Use only the policy excerpt and the user's information. Apply the conditions, "
    "alternatives, negations and exceptions literally. The last reply answers a "
    "clarification, never the original question by itself. Keep all stated facts fixed. "
    "An unmentioned fact is unknown, not false."
)
SINGLE="What should the interviewer do now?"
BINARY=(
    "Could the answer to the original question under this rule be {word}? "
    "It is possible if it already follows or if at least one completion of the "
    "missing facts would give that answer. A different answer might also be possible. "
    "If the rule is unrelated, count neither answer as possible."
)
ROT=tuple(tuple((i+j)%4 for i in range(4)) for j in range(4))
ORDERS=ROT+((0,1),(1,0),(0,1),(1,0))
TOKENS="ABCD"


def texts(turn):
    assert type(turn) is data.Turn
    stem=INSTRUCTIONS+"\n\n"+code.body(turn,False)+"\n\n"
    out=[]
    for i,order in enumerate(ORDERS):
        q=SINGLE if i<4 else BINARY.format(word=("Yes","No")[(i-4)//2])
        a=ACTIONS if i<4 else FEASIBLE
        options="\n".join(f"{c}. {a[ix]}" for c,ix in zip(TOKENS[:len(a)],order,strict=True))
        out.append(stem+q+"\n"+options+"\nReturn one letter.")
    assert len(set(out))==8
    return tuple(out)


@lru_cache(2)
def sequence(part):
    index={}
    slots=[]
    for turn in data.public(part):
        prompt=texts(turn)
        slots.append(index.setdefault(prompt,len(index)))
    return tuple(index),tuple(slots)


def stats(part):
    inputs,slots=sequence(part)
    return dict(unique=len(inputs),n=len(slots),calls=len(inputs)*8,
                prompts=checksum(inputs),map=checksum(slots))


def constrained(t,support):
    """Orthogonal projection onto the feasible pair of answer marginals.

    Positions of t are P(Yes possible), P(No possible). A training-informed
    support rule identifies X on each stratum: (Yes, No, More) or (More,
    Irrelevant). Absent such a rule these two probabilities do not identify
    the four class probabilities.
    """
    assert t.shape==(len(support),2) and ((t>=0.)&(t<=1.)).all()
    mask=support[:,0]
    expected=np.stack((mask,mask,np.ones(len(mask),bool),~mask),axis=1)
    assert np.array_equal(support,expected)
    projected=t+.5*np.maximum(0.,1.-t.sum(1,keepdims=True))
    projected[~mask]=t[~mask].mean(1,keepdims=True)
    yes,no=projected.T
    both=np.where(mask,yes+no-1.,yes)
    q=np.column_stack([yes-both,no-both,both,1.-yes-no+both])
    assert (q>-1.e-13).all() and (np.abs(q[~support])<1.e-13).all()
    np.testing.assert_allclose(q.sum(1),1.,atol=1.e-12)
    np.testing.assert_allclose(q[:,:2]+q[:,2:3],projected,atol=1.e-12)
    return np.clip(q,0.,1.)


def centered(v):
    return v-v.mean(axis=1,keepdims=True)


def signals(z,support):
    assert z.shape==(len(support),8,4) and np.isfinite(z).all()
    direct=np.stack([z[:,k,np.argsort(ORDERS[k])] for k in range(4)],axis=1)
    implied=np.stack([z[:,k,order.index(0)]-z[:,k,order.index(1)]
                      for k,order in enumerate(ORDERS[4:],4)],axis=1).reshape(len(z),2,2)
    score=implied.mean(axis=2)
    yes,no=score.T
    # Highest-entropy unconstrained coupling of two Bernoulli beliefs.
    both=np.column_stack([yes,no,yes+no,np.zeros(len(z))])
    q=constrained(expit(score),support)
    logq=np.log(np.maximum(q,1.e-3))
    y=np.column_stack([yes,0.*yes,yes,0.*yes])
    n=np.column_stack([0.*no,no,no,0.*no])
    # The L2 penalty applies to one direct logit, two binary logits with
    # independent coefficients, and one reconstructed probability vector.
    cols=dict(direct=centered(direct.mean(1)),yes=centered(y),no=centered(n),
              project=centered(logq))
    a=expit(score)
    truth=(a[:,0]>=.5).astype(int)*2+(a[:,1]>=.5).astype(int)
    mode=np.array([3,1,0,2])[truth]
    skill=both[np.arange(len(both)),mode]
    np.testing.assert_allclose(skill,both.max(1),atol=1.e-10)
    outputs={
        "one":direct[:,0].argmax(1),
        "rotate":cols["direct"].argmax(1),
        "legal":np.where(support,cols["direct"],-np.inf).argmax(1),
        "bits":mode,
        "product":np.where(support,both,-np.inf).argmax(1),
        "decode":q.argmax(1),
    }
    diagnostics=dict(projection=((a.sum(1)<1.)&support[:,0]),marked=truth==3,
                     direct=(direct.argmax(2)!=direct[:,0,:].argmax(1)[:,None]).any(1),
                     binary=((implied[:,:,0]>=0)!=(implied[:,:,1]>=0)).any(1),
                     diff=outputs["product"]!=outputs["decode"])
    return cols,outputs,diagnostics
