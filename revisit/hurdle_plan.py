"""An independent extension that uses only already scheduled predictions."""
import argparse
from functools import lru_cache
from . import hurdle as h, hurdle_score as scoring, possible_plan as old, possible_score as prev
from . import sharc as d, sharc_lock as barrier
from .engine import checksum, identity
from .seal import read,commit

PLAN=scoring.ROOT/"plan.json"
LOCK=scoring.ROOT/"lock.json"
FILES=("hurdle","hurdle_score","hurdle_plan","test_hurdle","sharc_tables","sharc_stats",
       "sharc_calibration","sharc_results","context_views","possible_fit","possible_score","possible_plan")


def design():
    return dict(date="2026-12-28",files={k:identity(f"revisit/{k}.py")for k in FILES},
        previous=old.verify(),ordered=list(d.LABELS),heads=h.ARM_HEAD,scale=list(d.SIZES),
        trials=list(d.TRIALS),fixed=list(h.FIXED),panels=list(h.PANELS),methods=list(h.METHODS),
        exposure="Known before specification: training and development support, empirical transition "
                 "counts and first 8B seed ordinary development scores in the original four tasks. "
                 "No new ShARC fit or prompt. No official test records or model predictions used. "
                 "All additional decisions reuse a subset of the earlier query inventory. "
                 "This study is an extension, not a change in the original test or stopping rule.",
        estimand="In the fixed study, isolate disagreement on terminal polarity. Each of nine experts "
                 "casts one vote per input. Compare the logarithmic pool against pooling separately "
                 "at each decision. Include the linear probability pool. The learned study separates "
                 "the roles of support restrictions, conditional pooling and disagreement as a feature.",
        trained="Use the previously defined 4B, 8B and 8B plus gpt-oss-120b settings. Five source-grouped "
                "out-of-fold predictions for exploration. Parameters fixed on development and reused on "
                "test. The original flat baseline honors support after fitting. The restricted baseline "
                "honors it in fitting. Both staged methods have more degrees of freedom. Price adds "
                "one measured disagreement column to the need-to-ask node. Bridge is the arithmetic "
                "average of Price and the restricted flat fit. No tuning of this split or hyperparameters.",
        fixed_checks=[list(c)for c in scoring.FIXED],trained_checks=[list(c)for c in scoring.FITS],
        metric="Positive is reduction in binary log loss on whether to ask in the fixed study or a gain "
               "in micro accuracy in the other. Two-sided paired sign flips at the source level. "
               "Holm correction and simultaneous resampled intervals within each of the two families. "
               "Declare a gain only when both the simultaneous lower limit is positive and adjusted "
               "p is below .05. Descriptive paired scores, regret, support failures and leave-one-source "
               "ranges. Historical maxima are descriptive point comparisons for two preset systems. "
               "No unpaired significance claims. All public development intervals are exploratory.",
        historical=scoring.RECORD,focus=list(scoring.FOCUS),floor=h.SMALL,ridge=h.RIDGE,
        bootstrap=scoring.BOOT,flips=scoring.SIGNS,seed=scoring.SEED)


def before():
    old.before()
    assert not barrier.TARGET.exists() and not scoring.path("test").exists()


@lru_cache(maxsize=1)
def verify():
    doc=read(PLAN)
    assert doc==design()
    return checksum(doc)


def register():
    before()
    assert not PLAN.exists() and not LOCK.exists() and not scoring.MODEL.exists()
    assert not scoring.path("dev").exists() and not prev.destination("dev").exists()
    assert not (d.ROOT/"possibility"/"queries").exists()
    commit(PLAN,design())
    return verify()


def trained():
    dev=read(scoring.path("dev"))
    params=read(scoring.MODEL)
    prior=read(prev.destination("dev"))
    tag=verify()
    assert not dev["dummy"] and dev["split"]=="dev" and dev["plan"]==params["plan"]==tag
    assert checksum(params["weights"])==dev["fit"] and tuple(sorted(params["weights"]))==h.PANELS
    assert len(dev["predictions"])==21 and dev["columns"]==prior["columns"] and dev["panel"]==prior["panel"]
    assert len(dev["scores"]["families"]["trained"]["rows"])==12
    return dict(plan=tag,results=checksum(dev),parameters=checksum(params),inputs=old.pinned())


@lru_cache(maxsize=1)
def pinned():
    assert read(LOCK)==trained()
    return checksum(read(LOCK))


def seal():
    before()
    assert not LOCK.exists()
    commit(LOCK,trained())
    return pinned()


def gate():
    if not LOCK.exists() or not barrier.TARGET.exists():
        raise PermissionError("Need fitted and original test locks")
    return checksum(dict(fitted=pinned(),inputs=old.gate()))


def audit():
    before()
    assert old.verify()==design()["previous"]
    assert len(scoring.FITS)==12 and len(scoring.FIXED)==2
    try:gate()
    except PermissionError:pass
    else:raise AssertionError("Unlocked")
    return checksum(design())


if __name__=="__main__":
    ops={f.__name__:f for f in (audit,register,verify,seal,pinned,gate)}
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=list(ops))
    name=p.parse_args().action
    print(name,ops[name]())
