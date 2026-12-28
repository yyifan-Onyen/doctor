"""An additional predictive study, independent of all earlier ShARC decisions."""
from argparse import ArgumentParser
from functools import lru_cache

from . import ahead as a
from . import ask_plan as writer
from . import context_study as context
from . import sharc as d
from . import sharc_lock as gate
from .engine import checksum, identity
from .seal import commit, read

BASE = a.serve.ROOT
PLAN = BASE/"spec.json"
MODEL = BASE/"fit.json"
LOCK = BASE/"dev-lock.json"


def report(part):
    assert part in ("dev","test")
    return BASE/(part+".json")


def spec():
    return dict(related=context.confirm(),author=writer.verify(),root=d.SHA,
                files={s:identity(s) for s in ("drsi/ahead_eval.py","drsi/ahead_eval.sh",
                    "revisit/ahead.py","revisit/ahead_plan.py","revisit/ahead_score.py",
                    "revisit/ahead_tests.py","revisit/context_views.py","revisit/sharc_stats.py")},
                scope="Separate secondary study, using the frozen context study and writing procedure as inputs. "
                      "No change to those systems, published hypotheses or contrasts. Added after the first "
                      "8B model fitting began, before any ShARC model outputs or any writer training. "
                      "Development labels and non-neural diagnostics have been observed.",
                rationale="Would the next decision depend on the answer to the proposed follow-up? "
                          "Force a wording on every example and append it to this example only. Read the "
                          "joint action table with the last response hidden. Repeat with its whitespace words "
                          "reversed. Omit both sides for invalid generations or if either would overflow. "
                          "Use the original wording for lexical signals in both variants. Charge separately.",
                assumption="Normalize the sixteen two-sided targets within a seed and average over seeds. "
                           "Assume equal answers and use the increment in expected 0-1 success after learning "
                           "the reply. A predictive score, not evidence of calibrated transition probabilities, "
                           "completion of the dialogue, a causal effect on a user or clinical value.",
                methods=a.MODELS, focus=a.REFERENCE, compare=a.COMPARISONS,
                fitting="Use the same 2270 public development labels, source folds, optimizer, ridge and "
                        "training-support projection as context/allow. Refit all models, no model selection. "
                        "One writer per size. Three extra table calls per turn from existing coupled weights. "
                        "Primary ShARC comparisons and costs stay separate.",
                family="One set of 24 two-sided simultaneous intervals. Both sizes versus each of the "
                       "four specified controls on micro accuracy, the ask/stop decision, and accuracy "
                       "on both members of ask/stop switches. Same clustered max-t bootstrap as for writing. "
                       "Condition on all models. Other numbers are descriptive.",
                draws=a.words.SAMPLES, seed=a.words.RNG)


def open_dev():
    context.before()
    assert not (BASE/"records"/"test").exists() and not report("test").exists()


def register():
    open_dev()
    assert not (BASE/"records").exists() and not PLAN.exists()
    assert not (d.ROOT/"scores").exists() and not (writer.BASE/"predictions").exists()
    assert all(not p.exists() for b in d.SIZES for p in writer.learn.paths(b)[1:])
    assert not any(f.exists() for f in (LOCK,report("dev"),MODEL))
    commit(PLAN,spec())
    return check()


@lru_cache(None)
def check():
    assert checksum(spec()) == checksum(read(PLAN))
    return checksum(read(PLAN))


def development():
    parent,words = context.pin(),writer.pinned()
    result = read(report("dev"))
    fit = read(MODEL)
    assert not result["fake"] and result["part"]=="dev"
    assert result["run"]==fit["plan"]==check()
    assert result["receipts"]==fit["receipts"] and result["weights"]==checksum(fit)
    assert len(result["labels"])==12 and len(result["joint"]["contrasts"])==24
    for b in d.SIZES:
        raw = fit["receipts"][str(b)]
        assert set(fit["sizes"][str(b)])==set(a.MODELS)
        assert len(raw["context"])==36 and len(raw["ahead"]["columns"])==6
        assert raw["ahead"]["source"]==a.serve.inputs(b,"dev")[1]
        for name in a.serve.VIEWS:
            for t in d.TRIALS:
                assert a.serve.outputs(b,"dev",t,name)[2]==raw["ahead"]["columns"][f"{name}/{t}"]
    return dict(plan=check(),context=parent,wording=words,fit=identity(MODEL),dev=identity(report("dev")))


def seal():
    open_dev()
    assert not LOCK.exists()
    commit(LOCK,development())
    return pinned()


@lru_cache(None)
def pinned():
    if not LOCK.exists():
        raise PermissionError("Unpinned preview model")
    assert checksum(development())==checksum(read(LOCK))
    return checksum(read(LOCK))


@lru_cache(None)
def permitted(part):
    if part=="dev":
        return check()
    assert part=="test"
    lock = pinned()
    return checksum(dict(plan=check(),model=lock,reading=gate.verify(),phrases=writer.test_entry()))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("task",choices=("register","check","seal","pinned","check-test"))
    task=ap.parse_args().task
    print({"register":register,"check":check,"seal":seal,"pinned":pinned,
           "check-test":lambda:permitted("test")}[task]())
