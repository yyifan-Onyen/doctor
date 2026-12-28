"""Conditional model run for the option-copy audit, after ordinary selection."""
import os
from argparse import ArgumentParser

from revisit import echo_check as plan, echo_readout as check
from revisit.engine import Engine


def main():
    parser = ArgumentParser()
    parser.add_argument("size", type=int, choices=check.stats.SIZES)
    size = parser.parse_args().size
    assert (int(os.environ["CUDA_VISIBLE_DEVICES"]), size) in ((4, 4), (5, 8))
    plan.assign()
    if not plan.selected()["available"]:
        print("Underfilled, no interviewer inference.")
        return
    jobs = check.queries()
    print("Eligible questions", {k: len(v) for k, v in jobs.items()})
    worker = Engine(size)
    for name, prompts in jobs.items():
        worker.run(plan.PRED, name, prompts, alphabet=check.controls.letters(name))
    check.done(size)


if __name__ == "__main__":
    main()
