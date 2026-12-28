"""Information in a possible reply. Conditioning is on the model's own
predicted annotation pattern. No official future action is visible.
"""
from collections import Counter

import numpy as np
from scipy.special import softmax

from drsi import ahead_eval as serve
from . import ask_metrics as words
from . import context_views as view
from . import sharc as d
from .engine import checksum

# The scalar variables act on the More logit. The log mean feature
# is common across actions, and both types of feature are estimated in a
# single ordinary four-class model. Each ablation gets its own refit.
MODELS = {
    "context": (),
    "lexical": ("lex",),
    "gain": ("lex","gain"),
    "other": ("lex","mean","other"),
    "ahead": ("lex","mean","other","gain"),
    "reverse": ("lex","mirror-mean","mirror-other","mirror-gain"),
}
REFERENCE = "ahead"
COMPARISONS = ("context","lexical","other","reverse")
ASK = d.LABELS.index("More")


def utility(table):
    """Equal response weights. Columns are actions after No, rows after Yes."""
    assert table.ndim == 3 and table.shape[1:] == (4,4)
    assert np.isfinite(table).all() and table.min() >= 0.
    np.testing.assert_allclose(table.sum((1,2)), 1., atol=1.e-11)
    yes = table.sum(2)
    no = table.sum(1)
    mean = (yes+no)/2.
    gain = (yes.max(1)+no.max(1))/2.-mean.max(1)
    variation = np.abs(yes-no).sum(1)/2.
    changed = 1.-np.trace(table, axis1=1, axis2=2)
    assert (gain >= -1.e-12).all() and (2*gain <= variation+1.e-12).all()
    assert (variation <= changed+1.e-12).all()
    assert (np.abs(gain[yes.argmax(1)==no.argmax(1)]) < 1.e-12).all()
    return mean, np.clip(gain,0.,.5), np.clip(variation,0.,1.), np.clip(changed,0.,1.)


def precision(words_in, scope):
    hits = sum((Counter(words_in)&Counter(words.tokens(scope))).values())
    return hits/max(1,len(words_in))


def indicators(turn, candidate):
    assert type(turn) is d.Turn
    q = words.tokens(candidate)
    past = [words.compare(q, words.tokens(text)) for text,_ in turn.history]
    return dict(in_rule=precision(q,turn.rule),
                in_description=precision(q,turn.scenario),
                prior=max((x[1] for x in past),default=0.),
                repeat=max((x[0] for x in past),default=0.),
                query=words.compare(q,words.tokens(turn.question))[1],
                length=min(len(q),32)/32., mark=float(candidate.endswith("?")))


def more_only(vector,scale=3.):
    z = np.zeros((len(vector),4))
    z[:,ASK] = np.asarray(vector)*scale
    return z


def base_features(turns, rows, valid):
    local = []
    for ok,turn,item in zip(valid,turns,rows,strict=True):
        candidate = serve.variants(item)[0] if ok else ""
        local.append(indicators(turn,candidate))
    result = {k:more_only([r[k] for r in local]) for k in local[0]}
    result["missing"] = more_only(~valid)
    return result


def measure(trials, valid):
    # Normalize within each full block BEFORE seed averaging, maintaining
    # equal weights for the three conditional joint distributions.
    raw = np.stack(trials)
    assert raw.shape == (3,len(valid),24) and np.isfinite(raw).all()
    complete = softmax(raw[:,:,8:],axis=2).mean(0).reshape(-1,4,4)
    mass = softmax(raw,axis=2)[:,:,8:].sum(2).mean(0)
    mean,gain,tv,off = utility(complete)
    logs = np.log(np.maximum(mean,1.e-7))
    logs -= logs.mean(1,keepdims=True)
    gain_vars = {"gain":more_only(2.*gain)}
    signals = dict(complete=mass, change=off, variation=tv,
                   follow=mean[:,ASK], sharp=mean.max(1))
    others = {k:more_only(v) for k,v in signals.items()}
    cols = {"mean":{"mean":logs},"gain":gain_vars,"other":others}
    for item in cols.values():
        for a in item.values():
            a[~valid] = 0.
    diagnostics = {k:np.where(valid, v, np.nan) for k,v in {**signals,"gain":gain}.items()}
    return cols, diagnostics


def simulated(b, turns):
    rng = np.random.default_rng(b+754)
    # Includes a few repeated words, incomplete generations and empty strings.
    rows = [dict(text=("" if i%229==0 else t.question),finish=("length" if i%171==0 else "stop"))
            for i,t in enumerate(turns)]
    valid = np.asarray([serve.variants(r) is not None for r in rows])
    samples = {k:[rng.normal(size=(len(turns),24)) for _ in d.TRIALS] for k in serve.VIEWS}
    return rows, samples, valid, {"example":checksum(rows)}


def extra(b, part, fake):
    turns = d.public(part)
    if fake:
        rows, matrices, valid, receipt = simulated(b,turns)
    else:
        rows, charge = serve.writer.columns(b,part,"write")
        _, info = serve.inputs(b,part)
        assert info["writer"] == charge and info["raw"] == checksum(rows)
        receipt = dict(source=info, columns={})
        matrices = {}
        valid = None
        for name in serve.VIEWS:
            matrices[name] = []
            for t in d.TRIALS:
                scores, flag, cost = serve.outputs(b,part,t,name)
                if valid is None:
                    valid = flag
                assert np.array_equal(valid,flag)
                matrices[name].append(scores)
                receipt["columns"][f"{name}/{t}"] = cost
        assert valid.sum() == info["audit"]["kept"]
    features = {"lex":base_features(turns,rows,valid)}
    summary = {}
    for side,tag in zip(serve.VIEWS,("","mirror-"),strict=True):
        z,diagnostics = measure(matrices[side],valid)
        features.update({tag+k:v for k,v in z.items()})
        summary[side] = diagnostics
    return features, summary, receipt


def design(bank, features, method):
    cols, x = bank.design("context")
    for kind in MODELS[method]:
        block = features[kind]
        cols += [kind+"/"+name for name in block]
        x = np.concatenate((x,np.stack(list(block.values()),axis=2)),axis=2)
    assert len(cols) == len(set(cols)) == x.shape[2] and np.isfinite(x).all()
    return cols,x


def learn(bank, features, rows, fold):
    y = np.array([r.outcome for r in rows])
    ids = np.arange(len(y))
    result = {}
    for method in MODELS:
        cols, x = design(bank,features,method)
        splits = [view.fit(x,y,ids[fold!=i]) for i in range(view.old.N)]
        result[method] = dict(names=cols, full=view.fit(x,y,ids), splits=splits)
    return result


def apply(bank, features, weights, fold):
    outputs = {}
    for method in MODELS:
        cols,x = design(bank,features,method)
        p = weights[method]
        assert cols == p["names"]
        if fold is None:
            raw = x@np.asarray(p["full"])
        else:
            raw = np.einsum("ijk,ik->ij",x,np.asarray(p["splits"])[fold])
        assert raw.shape == bank.support.shape and np.isfinite(raw).all()
        outputs[method] = view.project(raw,bank.support)[1][None]
    return outputs
