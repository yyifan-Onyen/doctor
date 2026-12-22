"""Transfer check (GOAL 4.3d): the earlier unrestricted interview protocol with 20B routing and judge.

The doctor writes all three turns in English; a 20B router releases the authored action/purpose and a
separate 20B context rates the last turn (drsi/interview.py, unchanged). Original 12 test
activities (48 tasks) plus the 24 confirmation tasks. Methods: base model and the final adapters of
Doctor RSI, SFT and GRPO from the Qwen3 runs of the same size. Starts its own workers with the
original free-interview worker (3,072-token context).

    DRSI_RUN=legacy-qwen3-4b DRSI_MODEL=4b ... python -m drsi.grounded.legacy
"""
import os
from pathlib import Path
import random
from .. import ablation_cases
from ..benchmark import cases, digest
from ..interview import rollout
from ..launch import workers
from ..study import OUT, ROOT, read, save, immutable, filehash
from .settings import ROUNDS, STEPS

SEEDS = (6221, 1731, 9083)


def arms():
    tag = os.environ["DRSI_MODEL_TAG"]
    # DRSI_MAIN_RUN / DRSI_GRPO_RUN name the Doctor RSI and GRPO runs whose final adapters are checked.
    main = ROOT / "checkpoints" / os.getenv("DRSI_MAIN_RUN", f"grounded-r5-{tag}")
    grpo = ROOT / "checkpoints" / os.getenv("DRSI_GRPO_RUN", f"grpo-r5-{tag}")
    out = [("raw", None)]
    for s in SEEDS:
        out.append((f"s{s}-on-r{ROUNDS}", read(main / f"s{s}-on-r{ROUNDS}.json")["adapter"]))
        out.append((f"s{s}-once", read(main / f"s{s}-once.json")["adapter"]))
        step = grpo / f"grpo-s{s}" / f"step-{ROUNDS * STEPS:03}"
        if step.exists():
            out.append((f"s{s}-grpo", str(step)))
    return out


def main():
    os.environ.pop("DRSI_WORKER_MODULE", None)
    splits = {"original": cases("test"), "confirmation": ablation_cases.cases()}
    OUT.mkdir(parents=True, exist_ok=True)
    with workers():
        for split, source in splits.items():
            for name, adapter in arms():
                dest = OUT / "legacy" / split / f"{name}.json"
                immutable(OUT / "legacy-inputs" / split / f"{name}.json",
                          dict(model=filehash(Path(adapter) / "adapter_model.safetensors") if adapter else None,
                               cases=digest(source)))
                if dest.exists():
                    continue
                jobs = [(c, "plain", 0) for c in source]
                random.Random(909).shuffle(jobs)
                save(dest, rollout(jobs, adapter))
                print("UNRESTRICTED", split, name, flush=True)


if __name__ == "__main__":
    main()
