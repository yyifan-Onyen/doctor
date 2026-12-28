"""Reference resolution using one narrative. Costs count only requested views.

All learned coefficients were fitted to the training pool. The offline
prediction panel shares forward passes for identical public prompts.
See probe_deploy for a single-turn implementation of the proposed reader.
"""
import argparse
from functools import lru_cache

import numpy as np
from . import probe_phrases as lexical, probe_votes as votes, probe_budget as allocation
from .engine import checksum

pm, st, f = votes.pm, votes.st, votes.f
Channel = votes.Channel
FAMILY = ("structured","structured-mean","odd","one","even","vocabulary","cues-scalars",
          "cues","scalars","full-structured","full-control","question","verify","raw",
          "last","middle","early","mean","all-grades","offset","full","full-mean")
PAIRED = "resolve-structured"
OVERVIEW = ("structured", "structured+notes", "structured+notes-one", "lex-structured",
            "resolve-structured", "resolve-structured-mean", "resolve-odd",
            "resolve-cues-scalars", "resolve-vocabulary", "resolve-cues")


@lru_cache(maxsize=10)
def cues(part,signed=True):
    texts=votes.records(part)
    return np.array([lexical.vote(lexical.parser.form(t),signed=signed) for t in texts])


def use_cue(v,channel):
    use=np.asarray(v)!=0
    return Channel(np.where(use,v,channel.logits),channel.calls*(~use),channel.tokens*(~use))


def scale(c,k):
    return Channel(c.logits*k,c.calls,c.tokens)


def resolvers(b,part,complete=True,flat=False,include_budget=True):
    # Inference uses the matched description only for an indirect reference.
    # A clear surface vote makes the two neural checks unnecessary.
    choices=votes.ARMS if complete else ("notes",)
    models=tuple(k for k in FAMILY if k in pm.MODELS and
              (k!='raw' or part in ('dev','reserve')) and
              part not in f.POOLS[pm.MODELS[k].core.pool] and
              (not flat or pm.MODELS[k].core.pool=="small"))
    learned=votes.bank(b,part,presets=models,forms=choices)
    notes=votes.records_read(b,part,"notes")
    first=cues(part)
    unsigned=cues(part,False)
    for k in FAMILY:
        if k not in learned:
            continue
        base=learned[k]
        extended=base.from_pair(notes)
        learned["resolve-"+k]=use_cue(first,extended)
        if k in ("vocabulary","structured","cues-scalars"):
            learned["lex-"+k]=use_cue(first,base)
            learned["unsigned-"+k]=use_cue(unsigned,extended)
            if complete:
                for m in ("match","check","tags"):
                    r=votes.records_read(b,part,m)
                    learned[f"resolve-{k}-{m}"]=use_cue(first,base.from_pair(r))
                    both=base.from_pair(scale(r,.5)).from_pair(scale(notes,.5))
                    learned[f"resolve-{k}-both-{m}"]=use_cue(first,both)
                    learned[f"added-{k}-both-{m}"]=Channel(
                        both.logits+3*first,both.calls,both.tokens)
    assert PAIRED in learned
    if include_budget:
        c=learned["structured"]
        for method,x in allocation.outputs(b,part).items():
            base=Channel(x,c.calls,c.tokens)
            learned["paid-"+method]=base
            learned["expanded-"+method]=use_cue(first,base.from_pair(notes))
        for k,k2 in ((PAIRED,"expanded-robust-320"),
                     ("resolve-structured-mean","expanded-spread-320"),
                     ("resolve-structured-mean","expanded-unique-640")):
            np.testing.assert_allclose(learned[k].logits,learned[k2].logits,atol=2e-6)
            for a,b_ in zip(votes.outcome(part,learned[k]),votes.outcome(part,learned[k2]),strict=True):
                np.testing.assert_array_equal(a,b_)
    return learned


def subset(b,part,complete,small):
    panel=resolvers(b,part,complete,flat=small,include_budget=False)
    for k in (*OVERVIEW,"resolve-full-structured","resolve-structured-match",
              "resolve-structured-both-check","added-structured-both-check",
              "unsigned-structured","resolve-raw"):
        if k not in panel:
            continue
        a,c,t=votes.outcome(part,panel[k])
        res=f.score(part,a)
        print(b,part,k,round(res["joint"]*len(c)/4),len(c)//4,
              *(round(100*res[h],3) for h in ("joint","unsupported")),
              round(c.mean(),3), round(t.mean(),1),checksum(a.tolist())[:10],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("size",type=int,choices=(4,8))
    p.add_argument("parts",nargs="+",choices=("screen","confirm","dev"))
    p.add_argument("--partial",action="store_true")
    p.add_argument("--small",action="store_true")
    a=p.parse_args()
    for name in a.parts:
        subset(a.size,name,not a.partial,a.small)
