"""Reader and prediction seals for answer feasibility, before ShARC test access."""
import argparse
from functools import lru_cache

from drsi import possible_eval as ev
from . import sharc as d, sharc_lock as barrier, context_study as context
from . import possible as m, possible_fit as fit, possible_score as scoring
from .engine import checksum,identity
from .seal import read,commit

PLAN=m.ROOT/"protocol.json"
PREFLIGHT=m.ROOT/"input-check.json"
LOCK=m.ROOT/"locked.json"
FILES=("revisit/possible.py","revisit/possible_score.py","revisit/possible_plan.py",
       "revisit/possible_fit.py","revisit/possible_tests.py","revisit/context_views.py",
       "revisit/context_study.py","revisit/sharc_calibration.py","revisit/sharc_stats.py",
       "drsi/possible_eval.py","drsi/possible_eval.sh")


def audit():
    manifest=dict(input=m.stats("dev"),code=identity(ev.__file__),
                  task=identity(m.__file__),trials={k:ev.preflight(k) for k in m.READERS})
    commit(PREFLIGHT,manifest)
    return checksum(manifest)


def design():
    v=read(PREFLIGHT)
    assert v["input"]==m.stats("dev") and v["code"]==identity(ev.__file__)
    assert v["task"]==identity(m.__file__) and len(v["trials"])==3
    for label,row in v["trials"].items():
        assert ev.model_info(label)==row["model"] and row["ids"]==[32,33,34,35]
        assert row["longest"]<ev.WINDOW
        assert len(set(row["tokens"][:4]))==len(set(row["tokens"][4:]))==1
    recorded={}
    for arm in ("direct","separate","coupled","shuffled"):
        recorded[arm]=identity(d.ROOT/"scores"/"dev"/"8"/(arm+"-27-ordinary")/"done.json")
    return dict(added="2026-12-28",basis="Designed after one 8B development trial and "
                    "inspection of ShARC support patterns. No official test records used. "
                    "No changes to the previous studies. Pretrained exposure cannot be excluded.",
                known=recorded,parent=context.confirm(),inputs=v["input"],check=v["trials"],
                procedures={k:identity(k) for k in FILES},date_in_template=ev.PREFIX_DATE,
                read="Answer directly in four cyclic orders or ask separately about the feasibility "
                "of each answer in two orders. Apply training support symmetrically. "
                "Separate analyses per frozen reader. The smaller systems combine an unadapted "
                "reader with three types of three adapted students at the same size. The large "
                "panel adds eight queries to gpt-oss-120b per example. Five held-source development "
                "folds, then full development estimates frozen before the test.",
                limits="Four direct and four binary probes require no new training actions. "
                "Systems using trained context models aggregate nine separate adapters and use "
                "2,270 extra labels for calibration. All singles and combinations budgeted separately.",
                fit=checksum(fit.settings()),goals=[fit.SECOND,fit.DESIGNATED],
                tests=dict(frozen=[list(v)for v in scoring.FIXED],augmented=[list(v)for v in scoring.COMBINED]),
                inference="Primary metric for these two supplementary families: micro accuracy. "
                "First compare three frozen readers at four calls. Then test gains for each of "
                "three systems over the previous unaugmented reader, the model with direct queries "
                "alone and shuffled branch training. Holm over 3 or 9 group sign flips per family. "
                "Simultaneous max-absolute-standardized-deviation intervals per family. "
                "Success requires adjusted p below .05 and interval above zero. Include all controls. "
                "Paired and other scores descriptive only. The designated 8B and mixed systems are "
                "compared with the two historical maxima by point estimates. Provide simultaneous "
                "bounds for our four scores, not significance against prior systems. The website "
                "closed and test records became public before these reader checkpoints.",
                scale=scoring.N,flips=scoring.SIGNS,seed=scoring.SEED,benchmarks=scoring.HIST)


def before():
    assert not (d.ROOT/"scores"/"test").exists() and not barrier.TARGET.is_file()
    assert not (m.ROOT/"queries"/"test").exists() and not scoring.destination("test").exists()


@lru_cache(None)
def verify():
    rec=read(PLAN)
    assert rec==design()
    return checksum(rec)


def register():
    before()
    assert not PLAN.exists() and not LOCK.exists() and not (m.ROOT/"queries").exists()
    assert not scoring.destination("dev").exists()
    commit(PLAN,design())
    return verify()


def receipt():
    record=read(scoring.destination("dev"))
    weights=read(scoring.FROZEN)
    tag=verify()
    assert record["part"]=="dev" and not record["dummy"] and record["plan"]==tag
    assert weights["protocol"]==tag and record["parameters"]==checksum(weights["parameters"])
    assert set(weights["parameters"])==set(fit.settings()) and len(record["labels"])==76
    assert read(context.destination("dev"))["columns"]==record["columns"]
    for key in m.READERS:
        _,proof=ev.columns(key,"dev")
        assert record["panel"][key]==proof
    return dict(protocol=tag,results=checksum(record),models=checksum(weights),context=context.pin())


@lru_cache(None)
def pinned():
    assert read(LOCK)==receipt()
    return checksum(read(LOCK))


def seal():
    before()
    assert not LOCK.exists()
    commit(LOCK,receipt())
    return pinned()


@lru_cache(None)
def gate():
    if not LOCK.is_file() or not barrier.TARGET.is_file():
        raise PermissionError("Need both ShARC and answer-availability locks")
    return checksum(dict(availability=pinned(),prior=barrier.verify()))


def check():
    before()
    assert not (m.ROOT/"queries").exists()
    rec=design()
    assert len(scoring.FIXED)==3 and len(scoring.COMBINED)==9
    try:gate()
    except PermissionError:pass
    else:raise AssertionError("unsealed access")
    return checksum(rec)


if __name__=="__main__":
    fn={v.__name__:v for v in (audit,check,register,verify,seal,pinned,gate)}
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=fn)
    print(fn[p.parse_args().action]())
