"""Second, independent assessment plan following the measured channel failure.

The first prediction grids, designs and any judgments in those grids stay
immutable. This document fixes the new estimands before generating ratings
or sampling the new closing frames. It does not designate the new answers
as replacements for the original primary measures.
"""
import argparse
from functools import lru_cache

from . import judge_mode as j
from . import recall_lock as base
from . import seal
from .engine import RUN, checksum, identity

ROOT = RUN / "ordinary-ratings"
PLAN = ROOT / "questions.json"
CHUNK = 128
LIMIT = 768
MODES = ("prefill", "normal")
B = (4, 8)
FOLLOW = "post-phase-ordinary"


def description():
    roots = dict(channel=j.fixed(), memory=base.verify())
    results = {p: checksum(seal.read(j.ROOT/p/"report.json")) for p in j.PARTS}
    return dict(
        roots=roots, observed=results, self=identity(__file__), chunk=CHUNK,
        model="local gpt-oss-120b", effort="low", cap=LIMIT, modes=list(MODES), temperature=0.0,
        chronology="The 32 development and 128 held sources with both orderings have been "
        "observed. The originally prefilled source, review, rewriting and closure grades on disk "
        "can also be known. This extension follows a large discrepancy. It cannot validate those "
        "results independently. The closing frames have not yet been generated.",
        opening="Use the complement of the 32/128 first sources, retaining all other sources. "
        "Repeat both option orders with a common cap in both modes, both orders must recover "
        "the correct item. One secondary test on the 896-source held complement. "
        "Mean of four wording indicators per source, ordinary minus prefill, the original "
        "inference function plus exact source sign reversal. Also compare joint and stable "
        "two-order choices, selected letters, stop reasons, time, tokens and kinds descriptively. "
        "Report each cohort separately. The supplement gets one ordinary rating for each "
        "remaining primary panel question, on the original option order, including calibration. "
        "Compare first and last action ratings, plausibility, agreement, closing and rewrite "
        "assessments, as descriptive reliability checks. Original short-budget calls and these "
        "ordinary calls differ in more than one respect. Avoid causal interpretation.",
        final_answer="Parse a stopped generation only. For ordinary generation require exactly one "
        "final channel marker then a stand-alone permitted letter allowing surrounding punctuation "
        "and whitespace. All other responses fail, with no retry or deletion. Do not store "
        "reasoning or free-form responses, save outcome, stop category and costs only.",
        memory="Evaluate all frozen memory-check prompts in the original order with the same options "
        "and seed 622, ordinary mode. Report old, new and Mistral four-way filter retention for every "
        "state and their intersections, even if zero. New screen is the conjunction of Mistral and "
        "ordinary GPT-OSS on all four variants. Use the original partition algorithm unchanged. Use "
        "the same initial questions, block order, assignment, original raw screen and dimensions as "
        "the first plan. Never rank or extract new frames using an interviewer result. If fewer than "
        "32 sources remain in a screen, report that comparison unavailable, still assess raw. "
        "Keep the two screens separate no matter which is larger. Append the ordinary ratings even "
        "when the primary study is evaluable. If the old study is underfilled, never lower its cutoff.",
        end_points="Use original recall_stats estimands on the new panel. Same two sizes, gates, "
        "stimulus exposure and methods, 20000 paired block draws, 12 and 36 simultaneous contrasts "
        "in separate supplemental families as in the first study. This is a sensitivity check. "
        "Do not pool repeated sources or claim independence. No feedback to any model.",
        note="The analysis of available-label sensitivity and channel shifts is exploratory. "
        "Freeze the actual readers and prediction scripts before making any new model calls.",
        column=FOLLOW,
    )


@lru_cache(None)
def verify():
    data=description()
    assert seal.read(PLAN)==data
    return checksum(data)


def register():
    assert not ROOT.exists()
    assert not (base.f.ROOT/"review-sample.json").exists()
    assert not base.f.raw_path(0).exists()
    seal.commit(PLAN,description())
    return verify()


if __name__=="__main__":
    opt=argparse.ArgumentParser()
    opt.add_argument("mode",choices=("register","verify"))
    print(register() if opt.parse_args().mode=="register" else verify())
