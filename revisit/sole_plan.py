"""Local registration of the one-observation intervention and a second test lock."""
import argparse
from functools import lru_cache
from itertools import product

from drsi import sole_eval as ev, sole_fit as fit
from . import sharc as data, sharc_plan as main, sharc_lock as gate
from . import sole_reply as few, sole_score as scores
from .engine import identity, checksum
from .seal import commit, read

PLAN=few.ROOT/"protocol.json"
FROZEN=few.ROOT/"adapters.json"
JOBS=tuple(product(data.SIZES,data.TRIALS,few.ARMS))


def design():
    samples={str(t):few.inventory(t)for t in data.TRIALS}
    token={}
    for b,t,m in JOBS:
        info=fit.token_receipt(b,t,m)
        assert info["prompt"]==samples[str(t)]["prompt"]
        assert info["rows"]==info["distinct"]==few.N
        ix=few.ARMS.index(m)
        assert info["counts"]==samples[str(t)]["targets"][ix]
        assert info["assigned"]==samples[str(t)]["assigned"][ix]
        token[fit.name(b,t,m)]=checksum(info)
    files=("revisit/sole_reply.py","revisit/sole_score.py","revisit/sole_plan.py",
           "revisit/sharc_stats.py","drsi/sole_eval.py","drsi/sole_block.sh")
    return dict(parent=main.check(),date="2026-12-28",n=few.N,samples=samples,
                tokens=token,trainer=fit.files(),version=fit.reference.program(),
                extra={name:identity(name)for name in files},
                conditions=list(few.ARMS),runs=len(token),
                design="One record for each uniquely labeled training pair. "
                       "A seeded coin chooses the observed entry before reading the actions. "
                       "All conditions retain that entry. Other side is real, permuted with "
                       "the same observed side and action, or missing. Same exact prompt, "
                       "target length, order, initialization and cost. Equal complete target "
                       "frequencies and cell exposures in the first two conditions. "
                       "Correct assignment of other labels across training rows is the treatment. "
                       "In the third condition each target contains half as many labels. "
                       "The original comparisons on all training data are unchanged.",
                decisions="Single prediction per masked prefix. Score the full-pair argmax "
                          "restricted to the 16 complete tokens, or singleton argmax per side "
                          "if no full label was trained. Also report two marginal readers. "
                          "Only histories are eligible. Primary outcome in this diagnostic is "
                          "exact both on the subset where one reply requires a question.",
                stats="Group all public records before selecting rows with history. Bootstrap "
                      "and sign-flip by source as in the original analysis. Holm over 4 contrasts "
                      "between linked and copied or omitted at each size. Descriptive secondary "
                      "study. Does not enter the original six tests.",
                contrasts=[list(x)for x in scores.TESTS],draws=scores.SAMPLES,seed=scores.SEED,
                flips=scores.FLIPS,parameters=dict(steps=fit.STEPS,batch=fit.BATCH,lr=fit.RATE,
                rank=fit.RANK,warmup=4,micro=[11,3]))


@lru_cache(None)
def verify():
    record=read(PLAN)
    assert record==design()
    return checksum(record)


def register():
    assert not PLAN.exists() and not gate.TARGET.exists() and not (data.ROOT/"scores"/"test").exists()
    # No one-row training and no primary training prior to this study.
    assert not list((fit.TRAIN/"logs").glob("*/begun.json"))
    assert not list((fit.reference.TRAIN/"logs").glob("*/begun.json"))
    assert not (few.ROOT/"scores").exists()
    commit(PLAN,design())
    return verify()


def receipt():
    design_hash=verify()
    report=read(few.ROOT/"report-dev.json")
    assert not report["dummy"] and report["protocol"]==design_hash
    assert report["part"]=="dev" and len(report["runs"])==18
    for b,t,m in JOBS:
        _,proof=ev.columns(b,m,t,"dev")
        assert proof==report["runs"][f"{b}/{t}/{m}"]
    return dict(protocol=design_hash,dev=checksum(report),
                models={fit.name(b,t,m):ev.trained(b,m,t)[1]for b,t,m in JOBS})


def seal():
    assert not FROZEN.exists() and not gate.TARGET.exists()
    assert not (few.ROOT/"scores"/"test").exists()
    commit(FROZEN,receipt())
    return pinned()


@lru_cache(None)
def pinned():
    assert read(FROZEN)==receipt()
    return checksum(read(FROZEN))


@lru_cache(None)
def test_entry():
    if not FROZEN.is_file() or not gate.TARGET.is_file():
        raise PermissionError("Primary and one-row locks required.")
    return checksum(dict(secondary=pinned(),primary=gate.verify()))


def check():
    obj=design()
    assert obj["runs"]==18 and len(obj["contrasts"])==4
    assert len(set(obj["tokens"].values()))==14
    assert len(ev.inputs("dev")[1])==1509
    assert all(v["assigned"]==[6666,6666,3333]for v in obj["samples"].values())
    assert sorted(v["changed"]for v in obj["samples"].values())==[1424,1460,1465]
    try:
        test_entry()
    except PermissionError:
        return "Design validated before any test score. "+checksum(obj)
    raise AssertionError("Use verify after freezing.")


if __name__=="__main__":
    tasks={"check":check,"register":register,"verify":verify,"seal":seal,"pinned":pinned,
           "check-test":test_entry}
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=tuple(tasks))
    print(tasks[parser.parse_args().stage]())

