"""Registration after the first 8B development trial, before new fitting.

The original ShARC studies and test-access barrier stay unchanged. This
follow-up has a second, independent gate that requires both sets of runs.
"""
from functools import lru_cache
from itertools import product
import argparse

from drsi import follow_eval as ev, follow_sft as fit
from . import sharc as d, sharc_plan as main, sharc_lock as parent
from . import follow_cells as task, follow_decode as f, follow_score as score
from .engine import checksum,identity
from .seal import commit,read

PLAN=task.ROOT/"protocol.json"
FROZEN=task.ROOT/"frozen.json"
JOBS=tuple(product(d.SIZES,d.TRIALS,task.ARMS))


def design():
    trial={str(t):task.inventory(t) for t in d.TRIALS}
    assert [z["changed"] for z in trial.values()]==[2884,2935,2872]
    items={}
    for b,t,arm in JOBS:
        manifest=fit.token_receipt(b,t,arm)
        z=trial[str(t)]
        assert manifest["prompt"]==z["prompt"] and manifest["distinct"]==z["distinct"]
        assert manifest["counts"]==z["counts"] and manifest["targets"]==z["labels"][task.ARMS.index(arm)]
        assert manifest["input"]==4287832 and manifest["rows"]==task.N
        assert manifest["output"]+len(d.records("dev"))<=fit.MAX_ASSIGNMENTS
        items[fit.name(b,t,arm)]=checksum(manifest)
    assert len(set(items.values()))==8
    known={}
    for arm in ("direct","coupled","separate","shuffled"):
        key=ev.original.folder(8,"dev",arm,27,"ordinary")/"done.json"
        known[arm]=identity(key)
    code=("revisit/follow_tests.py","revisit/follow_plan.py","revisit/follow_score.py",
          "revisit/follow_decode.py","revisit/sharc_stats.py","drsi/follow_eval.py","drsi/follow_block.sh")
    return dict(parent=main.check(),known_before_design=known,date="2026-12-28",
                interpretation="Proposed after 8B seed 27 development results including the "
                "1/24 stable-pair result for the one-code joint model. The new comparison "
                "is specified before any continuation-model fitting or test access.",
                labels=trial,receipts=items,trainer=fit.files(),upstream=fit.program(),
                implementation={k:identity(k) for k in code},runs=len(items),
                training="Order actual reply before its opposite. Append an extra token "
                "only on training rows with uniquely labeled alternatives. Compare the same "
                "label relinking as the parent. No EOS loss. Same 199 updates and 28,560 "
                "decision labels in both conditions. Identical first labels and token lengths.",
                reading="With history, normalize over the three training actions. Obtain both "
                "first-token margins independently and three conditional queries per direction. "
                "For each conditional mix in 1% uniform mass. Project the geometric mean of the "
                "resulting two factorizations to the first-token margins, predict the complete "
                "mode, and select the observed side. No history uses raw four-way classification.",
                projection=dict(smoothing=f.SMOOTH,residual=f.TOL,order=list(f.MODES),target=f.TARGET),
                metrics="For each size compare observed/paired with independent, exchanged "
                "kernel on the same first scores, and relinked training. Endpoint exact both "
                "on all eligible pairs, averaging three repetitions after scoring. Holm over "
                "six two-sided group sign flips. Simultaneous 95% bounds across six pair "
                "and six micro differences by max absolute standardized bootstrap deviation. "
                "Require adjusted p<.05, positive pair lower bound, and micro lower bound "
                "at least -0.01 for all six. Zero variance precludes passing. "
                "Other columns including previous models, stable-pair results, kernel losses "
                "and mode-compatibility bounds are descriptive.",
                tests=[list(z) for z in score.TESTS],samples=score.BOOT,flips=score.FLIPS,seed=score.SEED)


def before():
    assert not parent.TARGET.exists() and not (d.ROOT/"scores"/"test").exists()
    assert not (task.ROOT/"scores"/"test").exists() and not score.report("test").exists()


@lru_cache(None)
def verify():
    doc=read(PLAN)
    assert doc==design()
    return checksum(doc)


def register():
    before()
    assert not PLAN.exists() and not FROZEN.exists()
    assert not list((fit.TRAIN/"logs").glob("*/begun.json"))
    assert not (task.ROOT/"scores").exists()
    assert not score.report("dev").exists()
    commit(PLAN,design())
    return verify()


def receipt():
    tag=verify()
    res=read(score.report("dev"))
    assert not res["fake"] and res["protocol"]==tag and res["part"]=="dev"
    assert len(res["predictions"])==38 and len(res["costs"])==30
    models={}
    for b,t,arm in JOBS:
        _,proof=ev.columns(b,arm,t,"dev")
        assert res["costs"][f"{b}/{t}/{arm}"]==proof
        models[fit.name(b,t,arm)]=ev.trained(b,arm,t)[1]
    for b,t,arm in product(d.SIZES,d.TRIALS,score.DIAG):
        _,cost,r=ev.original.columns(b,"dev",arm,t,"ordinary")
        assert res["costs"][f"{b}/{t}/{arm}"]==dict(cost=cost,receipt=r)
    return dict(plan=tag,dev=checksum(res),fits=models)


def seal():
    before()
    assert not FROZEN.exists()
    commit(FROZEN,receipt())
    return pinned()


@lru_cache(None)
def pinned():
    record=read(FROZEN)
    assert record==receipt()
    return checksum(record)


@lru_cache(None)
def gate():
    if not FROZEN.is_file() or not parent.TARGET.is_file():
        raise PermissionError("ShARC and continuation studies require both locks")
    return checksum(dict(continuation=pinned(),parent=parent.verify()))


def check():
    before()
    rec=design()
    assert rec["runs"]==12 and len(rec["tests"])==6
    assert not (task.ROOT/"scores").exists()
    try:gate()
    except PermissionError:pass
    else:raise AssertionError("Test access")
    return checksum(rec)


if __name__=="__main__":
    opts={f.__name__:f for f in (verify,register,seal,pinned,gate,check)}
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=tuple(opts))
    print(opts[p.parse_args().action]())
