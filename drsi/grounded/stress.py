"""New-wording check (GOAL 4.3d): the same 432 test cases with a new opening, new target questions and
new wording of both kinds of patient evidence. Case keys are unchanged. The wording bank is the one
fixed for the 2507 study (supplement/probe.py) and is reused unchanged.

Run with a finished run's DRSI_RUN; evaluates the listed methods (names in the run's test folder).
    python -m drsi.grounded.stress raw prompt s6221-on-r8 ...
"""
import argparse
import csv
import os
from pathlib import Path
import random
from .benchmark import manifest, seed, REASONS, OUTCOMES
from .supplement.probe import WHY, LATER, ALTERNATE_QUESTIONS
from .settings import STEPS
from .study import CHECKPOINT, DATA, OUT, ROOT, ROUNDS, calibrate, evaluate, freeze, immutable, read
from ..launch import workers

BASELINES = {"raw": ("plain", "doctor"), "prompt": ("card", "doctor"), "oracle": ("oracle", "doctor"),
             "position": ("position", "doctor"), "20b": ("plain", "reader")}


def register():
    path = Path(__file__).with_name("scenes.tsv")
    with path.open() as f:
        scenes = [r[1:] for r in csv.reader(f, delimiter="\t") if r[0] == "test"]
    rows = manifest("test")
    for c in rows:
        fam = int(c["family"].split("-")[1])
        scene, a, need_a, b, need_b = scenes[fam]
        rng = random.Random(seed("new-writing", c["pair"]))
        c["opening"] = f"When I describe {scene}, {b} and {a} both come to mind. Let's take up just {c['focus']} this time."
        for j, (noun, need) in enumerate(((a, need_a), (b, need_b))):
            for axis, (old, new) in enumerate(((REASONS, WHY), (OUTCOMES, LATER))):
                k = 2 * j + axis
                state = next(x for x in range(3) if c["answers"][k] in [t.format(need=need) for t in old[x]])
                c["answers"][k] = rng.choice(new[state]).format(need=need)
                c["questions"][k] = rng.choice(ALTERNATE_QUESTIONS[axis]).format(noun)
    immutable(DATA / "stress.json", rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="+")
    args = parser.parse_args()
    freeze()
    register()
    os.environ["DRSI_WORKER_MODULE"] = "drsi.grounded.worker"
    with workers():
        if not (OUT / "reader-status.json").exists():
            calibrate()
        for name in args.methods:
            if name in BASELINES:
                mode, role = BASELINES[name]
                evaluate("stress", name, mode=mode, role=role)
            elif name == "react":
                from .react import evaluate as react_evaluate
                react_evaluate("stress")
            elif name.endswith("-grpo"):
                run = os.getenv("DRSI_GRPO_RUN", f"grpo-r5-{os.environ['DRSI_MODEL_TAG']}")
                folder = ROOT / "checkpoints" / run / f"grpo-{name.split('-')[0]}"
                evaluate("stress", name, str(folder / f"step-{ROUNDS * STEPS:03}"))
            else:
                card = name.endswith("-card")
                base = name.removesuffix("-card")
                evaluate("stress", name, read(CHECKPOINT / f"{base}.json")["adapter"], mode="card" if card else "plain")


if __name__ == "__main__":
    main()
