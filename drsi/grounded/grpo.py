"""GRPO baseline on the paired evidence-use task (GOAL 2.4, 4.1), trained with TRL's GRPOTrainer.

This controller (runtime env, standard library only) fixes each seed's case schedule, starts one TRL
learner per seed in the doctor project's own runtime env (``grpo_trl.py``), and evaluates the adapters.
From the base model, each step samples G complete interviews per training configuration with the plain
system prompt at temperature 1. The question letters are trained with the group-normalised structured
score S and the English reply with the group-normalised reader score Q; the structured choice is not
trained, as in Doctor RSI (see grpo_trl.py for how TRL's single advantage per completion carries both).

Budget: TRL uses one generation size for every step, so a seed trains on the same number of
configurations at every step: DRSI_GRPO_CONFIGS if set (Qwen3-1.7B: 192, user-approved), otherwise the
Doctor RSI collector's question paths over all rounds of the same seed (DRSI_RSI_RUN) spread evenly over
the ROUNDS*STEPS steps. Step STEPS*r+j takes the next configurations of round r in Doctor RSI's fixed order;
cases are never reused. Development is evaluated after every round; the final adapter is tested.

    DRSI_RSI_RUN=grounded-qwen3-4b DRSI_GRPO_GPU=6 python -m drsi.grounded.grpo fit|test|all
DRSI_GRPO_GPU may list several devices (e.g. 5,7) to train the seeds side by side.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time
from ..launch import authorized, workers
from .settings import STEPS
from .study import (CHECKPOINT, OUT, ROOT, ROUNDS, SEEDS, calibrate, evaluate, filehash, freeze, immutable,
                    read, round_cases, pool_name)

G = int(os.getenv("DRSI_GRPO_G", "8"))
LR = float(os.getenv("DRSI_GRPO_LR", "2e-4"))
MICRO = int(os.getenv("DRSI_GRPO_MICRO", "8"))
TOTAL = ROUNDS * STEPS
RSI_RUN = os.getenv("DRSI_RSI_RUN", "")
FIXED = int(os.getenv("DRSI_GRPO_CONFIGS", "0"))
TRL_VERSION = "1.17.1"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def budget(rep, r):
    """Question paths Doctor RSI's collector scored in round r of this seed (waits until known)."""
    path = ROOT / "runs" / RSI_RUN / "collection" / pool_name((rep, r, "on")) / "summary.json"
    while not path.exists():
        time.sleep(30)
    return read(path)["question_paths"]


def schedule(rep, folder):
    configs = FIXED or round(sum(budget(rep, r) for r in range(ROUNDS)) / G / TOTAL)
    rows = []
    for k in range(TOTAL):
        r, j = divmod(k, STEPS)
        cases = round_cases(r)[j * configs:(j + 1) * configs]
        if len(cases) < configs:
            raise RuntimeError("Not enough fresh cases for GRPO round")
        rows += [f"ask|{c['id']}" for c in cases] + [f"reply|{c['id']}" for c in cases]
    spec = dict(protocol=filehash(OUT / "protocol.json"), library=f"trl {TRL_VERSION} GRPOTrainer", G=G,
                temperature=1.0, lr=LR, steps=TOTAL, rounds=ROUNDS, micro=MICRO, rsi_run=RSI_RUN, seed=rep,
                configs_per_step=configs, matched=not FIXED, rows=rows)
    immutable(folder / "schedule.json", spec)
    return spec


def runtime_env(gpu):
    """The doctor project's runtime env (environment.yml), its libstdc++ and nvcc."""
    runtime = Path(os.environ["DRSI_ENV"])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(REPO), TRL_EXPERIMENTAL_SILENCE="1",
               CUDA_HOME=str(runtime), PATH=f"{runtime / 'bin'}:{os.environ['PATH']}",
               LD_PRELOAD=":".join(x for x in (str(runtime / "lib/libstdc++.so.6"), os.environ.get("LD_PRELOAD")) if x))
    return runtime / "bin" / "python", env


def start_trainer(rep, gpu, folder):
    python, env = runtime_env(gpu)
    log = (CHECKPOINT / f"trainer-s{rep}.log").open("a")
    cmd = [str(python), "-m", "accelerate.commands.launch", "--num_processes", "1", "--num_machines", "1",
           "--mixed_precision", "bf16", "--dynamo_backend", "no", "-m", "drsi.grounded.grpo_trl",
           "--folder", str(folder), "--seed", str(rep)]
    return subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)


def adapter_at(folder, k):
    return str(folder / f"step-{k:03}")


def done(folder):
    return (folder / f"done-{TOTAL - 1:03}.json").exists()


def fit():
    gpus = [int(g) for g in os.environ["DRSI_GRPO_GPU"].split(",")]
    if not set(gpus) <= authorized():
        raise ValueError("DRSI_GRPO_GPU must be within DRSI_GPUS")
    folders = {rep: CHECKPOINT / f"grpo-s{rep}" for rep in SEEDS}
    for rep in SEEDS:
        folders[rep].mkdir(parents=True, exist_ok=True)
        schedule(rep, folders[rep])
    pending = [rep for rep in SEEDS if not done(folders[rep])]
    running = {}  # process -> (seed, device); one learner per listed device at a time
    try:
        while pending or running:
            free = [g for g in gpus if g not in {d for _, d in running.values()}]
            while pending and free:
                rep, gpu = pending.pop(0), free.pop(0)
                running[start_trainer(rep, gpu, folders[rep])] = (rep, gpu)
            time.sleep(10)
            for proc in [p for p in running if p.poll() is not None]:
                rep, _ = running.pop(proc)
                if proc.returncode or not done(folders[rep]):
                    raise RuntimeError(f"GRPO learner for seed {rep} failed; see {CHECKPOINT}/trainer-s{rep}.log")
    finally:
        import signal
        for proc in running:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)  # the learner runs in its own session (start_new_session)
                proc.wait(timeout=120)
    for rep in SEEDS:
        for r in range(1, ROUNDS + 1):
            evaluate("dev", f"s{rep}-grpo-r{r}", adapter_at(folders[rep], STEPS * r))


def test():
    for split in ("dev", "test"):
        for rep in SEEDS:
            evaluate(split, f"s{rep}-grpo" if split == "test" else f"s{rep}-grpo-r{ROUNDS}",
                     adapter_at(CHECKPOINT / f"grpo-s{rep}", TOTAL))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fit", "test", "all"))
    args = parser.parse_args()
    if not RSI_RUN and not FIXED:
        raise ValueError("Set DRSI_RSI_RUN to the Doctor RSI run whose collection budget GRPO matches")
    import signal

    def stop(signum, frame):
        raise SystemExit(128 + signum)
    # Turn SIGTERM/SIGHUP into SystemExit so fit() terminates its learner processes on the way out.
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    freeze()
    os.environ["DRSI_WORKER_MODULE"] = "drsi.grounded.worker"
    from contextlib import nullcontext
    shared = bool(os.environ.get("DRSI_SOCKET_RUN"))
    with (nullcontext() if shared else workers()):
        if not shared:
            calibrate()
        if args.stage in ("fit", "all"):
            fit()
        if args.stage in ("test", "all"):
            test()


if __name__ == "__main__":
    main()
