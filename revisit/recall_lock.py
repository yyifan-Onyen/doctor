"""Fix the new closing question before drafting an answer or opening outcomes."""
from argparse import ArgumentParser
from functools import lru_cache
import math

from . import probe_plan as parent,probe_results as cascade
from . import recall_frames as f,recall_modes as model,recall_stats as stats
from . import seal,swap_state as data
from .engine import checksum,identity,column,cached,MODELS,choose

DESIGN=f.ROOT/"design.json"
CORE=("recall_frames","recall_modes","recall_stats","recall_tests","recall_lock",
      "author2","panel","engine","infer","closing","record","measure","swap_state","probe_results")
FILES=tuple("revisit/"+x+".py" for x in CORE)+("drsi/recall_read.sh","drsi/recall_read.py","drsi/chat.py")


def description():
    return dict(parent=parent.verify(),code={k:identity(k) for k in FILES},
        known="After observing both initial 1024-source evaluations, the six hand-written answers, the dev "
        "outcomes of the reserve readers and their cost. Reserve first readings and features have started "
        "but neither the joint summary nor the route analysis has been opened. The new writer and both "
        "checks come before the new interviewer readouts. Uses the same first questions as the reserve probe. "
        "Not independent of that study and no modification of its declared end point.",
        sources="768 reserve sources, eight to a block, one draft per source. Interleave levels of availability. "
        "Within each block, four remembered only for X, two remembered for both, two remembered for neither. "
        "Use each reviewed frame at most once per evaluation subset. All styles independent of correctness.",
        procedure="Substitute one reason string and both noun phrases. One wording from the prior closure work "
        "and one new wording. Exchange positions of the two noun phrases. All four replies retain the reason. "
        "At evaluation a policy sees a single generated reply and the public question, including the candidate "
        "purpose from the public answer menu. A manual exchange uses the exact public phase expressions. "
        "It uses no hidden flag, partner lookup or group. The generated frames and quality labels are kept "
        "separate from first-action training. No free generation or clinical application claim.",
        author=f.AUTHOR,n=f.DRAWS,review=f.REVIEW,judges=f.panel.MODELS,phase=f.ROLES,
        sampling=checksum([f.prompt(i) for i in range(f.DRAWS)]),
        filtering="Sample at most 2048 distinct normalized forms after syntax checks. Both local model judges "
        "must independently accept the intended four-state reading at every substitution with neutral content. "
        "Filtration does not see the interviewer's output. A diagnostic uses an assignment selected before "
        "these model checks. It can overlap with the screened sources and can include semantic errors. "
        "Target 768 items, reduce to the largest multiple of 32 if a category is exhausted. A study with "
        "fewer than 32 items is not scored. No observer is a human participant.",
        role="The writer and the larger GPT-OSS judge share a model family. Both evaluators use model-blind "
        "prompts. The case writer shares a family with the two Qwen3 readers.",
        models={str(k):str(v.name) for k,v in MODELS.items()},board=[4,5],index=stats.SPLIT,
        phases=model.READS,policies=model.COLUMNS,initial=stats.TRAVEL,target=stats.FOCUS,
        main=stats.MAIN,other=stats.SECONDARY,summaries=stats.METRICS,
        endpoint="Joint means four-state decoding averaged over label order and the input-only time exchange. "
        "Direct is the original single statement-order prompt. Average averages both orders. All choices of "
        "an initial question and all four possible final replies must succeed on every interview from a source. "
        "For runs with no reachable follow-up, all correct first actions suffice. Exposed restricts to sources "
        "with at least one inquiry. Error is the probability of a final summary inconsistent with the wanted "
        "item or the evidence after the selected path. Pool equally by source after taking the mean over first "
        "action seeds, if applicable. The reference reader and its budget stay fixed.",
        criteria="Within the screened cases, simultaneously compare the new full procedure to its same first "
        "reader with Average and the earlier first reader with Average. Report improvement only for positive "
        "lower interval endpoints on all-source full paths and exposed paths plus upper error difference at "
        "most one point. Require all at both sizes for cross-size claims. Secondary family on full paths and "
        "on each of the change and stable subsets. No interval for deterministic contrasts. Report the raw "
        "draft panel descriptively even on disagreement.",
        draws=stats.DRAWS,seed=stats.RNG,
        uncertainty="Paired block bootstrap within each of four availability strata. Sample eight-source blocks "
        "with replacement, reusing the indicators for every system and size, recomputing ratios. 95th "
        "percentile by rank, higher, of absolute centered differences standardized by bootstrap SD (ddof=1), "
        "max over 12 primary and separately over 36 secondary contrasts. No coverage for authoring, review "
        "selection, other prompts or model fitting.")
    

@lru_cache(None)
def verify():
    doc=seal.read(DESIGN)
    assert checksum(description())==checksum(doc)
    return checksum(doc)


def register():
    if not DESIGN.exists():
        assert not f.ROOT.exists()
        for b in stats.SIZES:
            assert not cascade.path(b,"reserve").exists()
            assert not column(b,stats.SPLIT,"direct").parent.exists()
        seal.commit(DESIGN,description())
    return verify()


def manifest(b):
    tag=verify()
    selected=f.selected(tag)
    table=model.grid(data.corpus("reserve"),selected)
    files={}
    for name,requests in table.items():
        path=column(b,stats.SPLIT,name)
        meta=seal.read(path.with_suffix(".json"))
        alphabet="AB" if name in model.READS[:2] else "ABCD"
        assert meta["model"]==str(MODELS[b]) and meta["temperature"]==0
        assert meta["adapter"]=="base" and meta["digest"]==checksum(requests) and meta["alphabet"]==alphabet
        assert meta["n"]==len(requests)==len(set(requests))==meta["unique"]
        records=cached(b,stats.SPLIT,name)
        assert len(records)==len(requests)
        for r in records:
            assert r["finish"]=="menu" and len(r["score"])==len(alphabet)
            assert all(math.isfinite(x) for x in r["score"])
            assert r["text"]==alphabet[choose(r["score"])] and not r["memoized"]
        files[name]=dict(file=identity(path),meta=checksum(meta),n=len(requests))
    return dict(b=b,plan=tag,assignment=checksum(selected),columns=files)


def done(b):
    doc=manifest(b)
    seal.commit(f.ROOT/f"predicted-{b}.json",doc)
    print(b,"sealed",checksum(doc))


@lru_cache(None)
def complete():
    tag=verify()
    signatures=[]
    for b in stats.SIZES:
        inp=seal.read(f.ROOT/f"predicted-{b}.json")
        assert inp==manifest(b)
        signatures.append(checksum(inp))
    return checksum([tag,signatures])


if __name__=="__main__":
    options=dict(verify=verify,register=register,complete=complete)
    p=ArgumentParser()
    p.add_argument("action",choices=tuple(options))
    opt=p.parse_args()
    print(options[opt.action]())
