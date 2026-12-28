"""Archive the design before computing a single forward on the 768 sources.

The 4B first study was already open. The supplemental cases use a new set
of events, not a new questionnaire or an independent narrative author.
This file is a local integrity check. It is not a timestamp authority.
"""
from argparse import ArgumentParser
from itertools import product
from functools import lru_cache
from pathlib import Path

from . import reserve, seal, swap_state as st, swap_match as reference
from . import probe_models as pm, probe_budget as allocation, probe_scalar as scalar
from . import probe_replay as legacy, probe_results as results
from .engine import checksum, column, identity
from .search import SEEDS

FILE=st.ROOT/"design.json"
EXTRA="""swap_state swap_fit swap_trial swap_match swap_clauses swap_restate
probe_plan probe_budget probe_scalar probe_models probe_phrases probe_solution probe_deploy
probe_votes probe_reference probe_results probe_replay public_links reserve cascade cascade_run
live_vote efficient exit_time local_vote aggregate attachment contrast_terms experts qualified
margins policy engine search record heuristics strong_rules measure seal fixed make""".split()


def code():
    paths=[Path("revisit")/(label+".py") for label in EXTRA]
    paths.extend(map(Path,("drsi/probe_replay.sh","revisit/device.sh")))
    return seal.code() | seal.digest(paths)


def weights(size,large):
    files=[seal.attest(size),scalar.path(size),*allocation.paths(size)]
    for name in (tuple(pm.MODELS) if large else pm.SMALL):
        folder=pm.base(size,name)
        files.extend((folder/"manifest.json",folder/"parameters.npz"))
    for seed in SEEDS:
        files.extend((reference.cascade_run.cascade.filename(size,seed),
                      reference.cascade_run.live_vote.entry(size,"constant",seed)))
    if large:
        files.extend((results.path(size,"dev"),results.HERE/f"actions-{size}-dev.json"))
        for style,part in product(st.STYLES,("fit","dev")):
            files.append(st.directory(size,part,style)/"log.json")
        for tag in reference.recipes(size):
            files.append(reference.file(size,"dev",tag))
    return seal.digest(files)


def exercise(b):
    book=allocation.retrieve(b)[0]
    assert len(book["robust-320"]["paid"])==320
    for name in pm.MODELS:
        reader=pm.Model.load(b,name)
        if reader.spec.core.pool=="small":
            assert reader.details["n"]==(320 if reader.spec.core.propagated else 1280)
        else:
            assert reader.details["n"]==1344
    scalar.verify(b)
    assert reference.cascade_run.cascade.protocol("read")
    for t in SEEDS:
        ref=reference.interpreter(b,t)
        assert ref.rules is not None
    d=seal.read(results.path(b,"dev"))
    assert d["pipeline"]==identity(results.__file__) and d["part"]=="dev" and d["size"]==b
    assert checksum(seal.read(results.HERE/f"actions-{b}-dev.json"))==d["choices"]
    assert len(d["summary"])==214 and d["episodes"]==192
    for k in results.TESTS:
        assert k=="orig-paired" or k in d["deltas"]
    print("development",b,checksum(d),d["summary"][results.PRIMARY]["rates"]["joint"])


def untouched():
    for b in results.SIZES:
        pending=[
            st.ROOT/str(b)/"reserve",reference.ROOT/str(b)/"reserve",
            st.ROOT/"restate"/str(b)/"reserve",column(b,legacy.SPLIT,"base").parent,
            legacy.path(b),results.path(b,"reserve"),results.HERE/f"actions-{b}-reserve.json"]
        assert not any(p.exists() for p in pending),[p for p in pending if p.exists()]


def design(large=True):
    # Only public hashes of the fresh set are needed. No probe evaluation
    # and no example-specific decisions occur during the integrity check.
    manifest=reserve.HERE/"manifest.json"
    data=reserve.HERE/"interviews.jsonl"
    x=seal.read(manifest)
    assert x["rows"]==identity(data) and x["generator"]==identity(reserve.__file__)
    assert x["origin"]==identity(reserve.a.RESULTS/"manifest.json")
    assert x["rows"]=="0de53d83675d16bfa9538d69f935c2d8679e5b25ab02c8097653a6b3b0126089"
    assert identity(manifest)=="328ef0e8e3c6a759005e4dc28216b37e7ec86198ad8dea942f24b41b91423c1d"
    panel={str(b):dict(artifacts=weights(b,large),readings=reference.recipes(b),
                  calibrated=reference.selected(b),previous=legacy.grid(b),choices=legacy.configs(b))
               for b in results.SIZES}
    return dict(code=code(),cases=seal.digest([manifest,data]),sizes=panel,
                development=identity(results.HERE/"comparison-dev.json") if large else None,
                n=reserve.N, training="A paid bit for each of the 320 fitting sources. "
                   "The same solver under 25 allocation controls. Additional large models pay 1344 bits. "
                   "Separate costs for pilots, confirmation, and independent recovery checks.",
                known="Post hoc relative to first 4B test results and 8B development. "
                   "All open partitions were used for method design. "
                   "Mechanical key parsing fails on a known noun phrase. Keep it unchanged. "
                   "The test authors and some latent contrasts recur.",
                readouts=st.STYLES, name=results.PRIMARY, comparator=results.BASE,
                metrics=results.STATS, diagnostic=results.SECONDARY,
                alignment="For numerals keep the exact arithmetic reader. For an independent reference "
                   "check signed word support. Otherwise combine two paired residual contrasts, "
                   "public surface cues and, if available, the A/B reversal margin of Notes.",
                old="Use the coefficients in the first protocol or those trained before its test. "
                   "On both sizes comparison with the original GPU baselines requires a completed "
                   "original protocol and weights matching its per-size seal. Shared frozen closer.",
                unit="Mean across all 768 sources without reweighting. Average outcomes of "
                   "the three fixed legacy versions after grouping, before resampling. "
                   "No averaging over the logits of different fitted versions.",
                statistics="10,000 source bootstrap resamples and two-sided paired sign flips. "
                   "Use Holm over the two primary size tests, and separately across 32 secondary "
                   "joint contrasts. Other metrics and the rest of the grid are descriptive. "
                   "Full encounter direction must be positive. One-sided 95 percent upper bound "
                   "on extra unsupported assertions must be at most one percentage point. "
                   "When no increase is observed use the exact zero-event safeguard.",
                decision="No modification of the first study. No broad superiority claim "
                  "from best-of-grid comparisons or shared source families.")


@lru_cache(maxsize=1)
def verify():
    digest=checksum(design())
    assert checksum(seal.read(FILE))==digest
    return digest


def register():
    if not FILE.exists():
        untouched()
        for b in results.SIZES: exercise(b)
        assert len(reserve.read())==4*reserve.N
        seal.commit(FILE,design())
    return verify()


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("operation",choices=("preflight","register","verify"))
    op=p.parse_args().operation
    if op=="preflight":
        untouched()
        print("No reserve inferences. Partial design",checksum(design(False)))
    else:
        print(op,register() if op=="register" else verify())
