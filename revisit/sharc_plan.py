"""Freeze the external ShARC hypotheses before training or scoring on GPU.

A separate final manifest will pin all model outputs before the public
test file is read. No dependency on the primary interview experiments.
"""
import argparse
from functools import lru_cache

from drsi import sharc_eval as ev
from drsi import sharc_sft as sft
from . import sharc as data
from . import sharc_code as labels
from . import sharc_surface as surface
from . import sharc_policy as policy
from .engine import checksum, identity
from .seal import read, commit, attest

REG=data.ROOT/"design.json"
BOOT=20000
SIGNS=99999
SEED=317059
PRIMARY=("coupled",("shuffled","separate","direct"))
ENDPOINT="ask"
TESTS=tuple((b,PRIMARY[0],other) for b in data.SIZES for other in PRIMARY[1])
VIEWS={"ordinary":ev.OPTIONS,"no-rule":labels.ARMS,"no-history":labels.ARMS}
REFERENCES={"micro":("BiAE",.779),"macro":("DGM",.812)}
FILES=(
    "drsi/sharc_eval.py","drsi/sharc_eval.sh","drsi/sharc_block.sh",
    "revisit/sharc_policy.py","revisit/sharc_surface.py","revisit/sharc_plan.py",
)


def sources():
    return dict(sft.files(),**{f:identity(f) for f in FILES})


def design():
    return dict(
        study="Decision making with one recorded follow-up, separate from the synthetic interviewer",
        data=checksum(read(data.ROOT/"dataset.json")),
        source=sources(),upstream=sft.program(),
        public=dict(url=data.URL,hash=data.SHA,license=data.LICENSE),
        comparisons=TESTS,primary=ENDPOINT,
        frozen=ev.FROZEN,policies=policy.NAMES,views=VIEWS,controls=surface.MODES,
        cpu={k:checksum(surface.load(k)) for k in surface.MODES},
        gpu={str(b):identity(attest(b)) for b in data.SIZES},
        sft={sft.name(b,t,m):checksum(sft.token_receipt(b,t,m))
             for b in data.SIZES for m in labels.ARMS for t in data.TRIALS},
        limits=dict(episodes=21890,assignments=28560,dev=2270,ceiling=32768,steps=199,
                    batch=110,lr=6.e-5,rank=16,epochs=1,models=data.SIZES,trials=data.TRIALS),
        agent=(
            "Predict both decisions before indexing by the actual Yes or No response. "
            "No evaluation-time pairing, sibling flag or future question available. "
            "Direct model applied to the observed turn for actual results. Additional "
            "opposite calls for direct-link counted separately. No-history turns use four actions."
        ),
        decoding=(
            "Coupled and shuffled choose a two-cell prediction maximizing p(a,-)+p(-,b)+p(a,b). "
            "Separate chooses each side using its four singleton likelihoods. "
            "The alpha=.5 marginal, unit marginal, independent projection and full-only MAP are "
            "secondary. The direct and separate linkage priors use training siblings only. "
            "Use original four action outputs for no history. Average scores over 3 seeds. "
            "Averaging logits or models is outside the primary comparison."
        ),
        target=(
            "Exact decision on both versions of a prefix when exactly one version requires "
            "another follow-up. Require agreement across repetitions on each side. "
            "The confirmatory family in this external experiment has 2 sizes by 3 controls. "
            "Report this subgroup even when small or negative. Secondary strata: all pairs, "
            "different labels, same labels. All duplicates remain in official scores."
        ),
        inference=dict(
            unit=(
                "Group records by connected components linking equal nonempty source URL, "
                "identical rule or same tree ID, within split. Model never sees metadata. "
                "Report overlaps with development and training. Report a second descriptive "
                "estimate restricted to disjoint components if overlap is nonzero."
            ),
            primary=(
                "Average three seed-wise indicators per pair, count every pair equally. "
                "Resample source components with replacement, retaining all arms and seeds together. "
                "95% percentile intervals for differences. Two-sided cluster sign flip "
                "using centered-null zero and whole component sums. Holm across six p values. "
                "Differences without variation across all contributing clusters are descriptive. "
                "Claim replicated only if positive vs all three at both sizes with adjusted p<.05. "
                "These conditional paired tests assume sign symmetry at cluster level."
            ),
            rng=SEED,flips=SIGNS,resamples=BOOT,
        ),
        system_metrics=(
            "All turns: micro, mean recall over the four classes, ask-vs-other accuracy. "
            "Keep unchanged versions and actual query-level predicted probabilities for diagnostics. "
            "Report pointwise uncertainty, condition on three training seeds, summarize run dispersion. "
            "Secondary only; no topical transfer claims or clinical evaluation."
        ),
        external=dict(
            decision_references=REFERENCES,url="https://sharc-data.github.io/leaderboard.html",
            caution=(
                "Fixed historical point estimates for different systems. Compare same released "
                "split and label definition, not BLEU or end-to-end ranking. Do not infer paired "
                "significance from published summaries. Test public since 2024; possible pretraining."
            ),
        ),
        disclosure=(
            "We inspected training and development data, prior publications and rule-based and "
            "sparse development controls before this preregistration. The choice of the ask-switch "
            "subset is informed by a latest-answer baseline with 0/91 there and 149/283 overall. "
            "The archive layout and test set size were known. No public test labels have been used "
            "to develop the model. Held-evaluation code and weights will be pinned separately."
        ),
    )


@lru_cache(None)
def check():
    spec=design()
    assert checksum(spec)==checksum(read(REG))
    return checksum(spec)


def register():
    assert not REG.exists() and not (data.ROOT/"scores").exists()
    assert not (data.ROOT/"controls"/"test").exists()
    for b in data.SIZES:
        for m in labels.ARMS:
            for t in data.TRIALS:
                path,weights=sft.paths(b,t,m)
                assert not weights.exists() and not (path/"begun.json").exists()
    assert not (data.ROOT/"sealed.json").exists()
    spec=design()
    commit(REG,spec)
    return check()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("register","verify"))
    print("Design",register() if p.parse_args().command=="register" else check())
