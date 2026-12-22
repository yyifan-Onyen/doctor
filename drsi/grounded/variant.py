"""Run the study controller (e.g. a DRSI_VARIANT selection ablation) without starting its own inference
workers when DRSI_SOCKET_RUN names a run whose doctor and reader workers are already serving.

    DRSI_VARIANT=random DRSI_RUN=grounded-qwen3-4b-random DRSI_SOCKET_RUN=grounded-qwen3-4b \
        bash drsi/grounded/gpu_job.sh variant all
The study code, protocol and outputs are exactly those of ``study.py``; only worker ownership differs.
"""
import argparse
from contextlib import nullcontext
import os
from . import study
from ..launch import workers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("all", "fit", "dev", "test"))
    args = parser.parse_args()
    study.freeze()
    os.environ["DRSI_WORKER_MODULE"] = "drsi.grounded.worker"
    shared = bool(os.environ.get("DRSI_SOCKET_RUN"))
    with (nullcontext() if shared else workers()):
        # Reader calibration is registered once per run; the 20B reasoning decode is not bit-identical
        # across server instances, so a rerun would trip the frozen-record check.
        if not (study.OUT / "reader-status.json").exists():
            study.calibrate()
        if args.stage in ("all", "fit"):
            study.fit()
        for split in ("dev", "test"):
            if args.stage in ("all", split):
                study.evaluation(split)


if __name__ == "__main__":
    main()
