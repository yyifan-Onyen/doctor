"""Freeze a separate conditional-phrasing experiment and its development outputs."""
from argparse import ArgumentParser
from functools import lru_cache

from drsi import ask_eval as serve, ask_sft as learn
from . import ask_metrics as metric, ask_words as design, sharc as d
from . import sharc_plan as main, sharc_calibration as add, sharc_lock as gate
from .engine import checksum,identity,weights
from .seal import commit, read

BASE=design.ROOT
PLAN=BASE/"plan.json"
TEST=BASE/"seal.json"


def design_card():
    return dict(
        training=main.check(),secondary=add.check(),
        code={path:identity(path) for path in (
            "drsi/ask_eval.py","drsi/ask_eval.sh","drsi/ask_sft.py","drsi/ask_sft.sh",
            "revisit/ask_words.py","revisit/ask_metrics.py","revisit/ask_plan.py",
            "revisit/sharc_results.py","revisit/sharc_stats.py","drsi/sharc_eval.py",
            "revisit/infer.py","revisit/engine.py")},
        dataset={str(b):checksum(learn.tokens(b)) for b in d.SIZES},
        stage="After development frequencies and before any GPU evaluation or training on ShARC. "
              "Check scores used artificial strings and synthetic decision scores. Public reports known.",
        method="One additional LoRA per size shared across decision seeds and arms. Train with final stop "
               "on 4200 sampled follow-ups from 6804 training questions. Single seed 27, selected with 14827. "
               "One reference per training record, no collections from held inputs. "
               "Qwen3 chat without thinking, greedy, up to 64 generated tokens. Use every public input.",
        decisions=metric.ACTIONS, alternatives=design.ARMS,
        primacy="Separate secondary experiment. Never use wording or extra labels to change a decision. "
                "No claim of reproducing official BLEU or measuring semantic correctness. Do not substitute "
                "for any primary paired test. The supervised writer and expanded ensemble cost extra.",
        metrics="Use NFKC casefolded word tokens, multiset F1, lexical exact, no credit for length or empty reference. "
                "Report among all labeled requests, also average over unique normalized references. "
                "Separately score prior-question repetition. Score each decision if exact, multiplying by F1 for requests. "
                "Average distinct rows on the official set. For ask transitions use the product for both sides, "
                "with duplicate references averaged before forming products and same-side decisions checked.",
        conditions="Eight comparisons of authoring: within size the supervised score minus frozen and no rule "
                   "on all requests, then minus blank or reversed last replies only on requests with history. "
                   "Six decision comparisons: action-gated lexical F1 over ask pairs, using this fixed writer. "
                   "Compare coupled to direct, separate and shuffled. Calibrated related and pseudo are descriptive. "
                   "The generator-only stage is independent of fitted choices.",
        inference="Source components as in the main protocol. Use a common draw of contributing components "
                  "within each family. Reweight by number of observations. Drop empty resamples, "
                  "max of absolute centered differences scaled by bootstrap SD, 95th percentile. "
                  "No interval on zero empirical SD. No claim about uncertainty across new training runs.",
        contrasts=metric.CONTROLS,draws=metric.SAMPLES,seed=metric.RNG
    )


def register():
    assert not gate.TARGET.exists() and not TEST.exists() and not PLAN.exists()
    assert not (d.ROOT/"scores").exists() and not (BASE/"predictions").exists()
    for b in d.SIZES:
        assert all(not x.exists() for x in learn.paths(b)[1:])
        for arm in add.s.code.ARMS:
            for seed in d.TRIALS:
                assert all(not x.exists() for x in gate.paths(b,seed,arm))
    commit(PLAN,design_card())
    return verify()


@lru_cache(maxsize=1)
def verify():
    obj=read(PLAN)
    assert checksum(obj)==checksum(design_card())
    return checksum(obj)


def fitted():
    manifests={}
    for b in d.SIZES:
        _,root,folder=learn.paths(b)
        done=read(root/"done.json")
        assert done["weights"]==weights(folder)
        columns={}
        for arm in design.ARMS:
            _,columns[arm]=serve.columns(b,"dev",arm)
        manifests[str(b)]=dict(train=checksum(done),columns=columns)
    locked=BASE/"result"/"writer-dev.json"
    check=metric.compute("dev",with_decisions=False)
    assert checksum(read(locked))==checksum(dict(data=check,plan=verify()))
    return dict(key=verify(),fitted=manifests,writer=identity(locked))


def seal():
    assert not TEST.exists() and not gate.TARGET.exists()
    assert not (BASE/"predictions"/"test").exists()
    commit(TEST,fitted())
    return pinned()


@lru_cache(maxsize=1)
def pinned():
    before=read(TEST)
    assert checksum(before)==checksum(fitted())
    return checksum(before)


@lru_cache(maxsize=1)
def test_entry():
    if not TEST.exists():
        raise PermissionError("Unsealed question generation study")
    return checksum(dict(actions=gate.verify(),wording=pinned()))


def test():
    for function in (test_entry, lambda: serve.spec(4,"test","frozen"), lambda: d.records("test")):
        try:
            function()
        except PermissionError:
            continue
        raise AssertionError("Unexpected access to held-out questions")
    design.test()
    metric.test()
    print("Closed",checksum(design_card()))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("action",choices=("test","register","verify","seal","pinned","check-test"))
    args=parser.parse_args()
    print({"test":test,"register":register,"verify":verify,"seal":seal,"pinned":pinned,"check-test":test_entry}[args.action]())
