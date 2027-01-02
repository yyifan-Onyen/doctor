"""One GRPO run on one card. Start it with scripts/train.sh; every number of GOAL.md 4.1 is in SETTINGS.

Taken over from the patient project (virtual_patient, patientrsi/train.py at d5c1668), which ran into these with verl 0.10.0 and vLLM 0.22.1: load_format auto, the torch kernel, sdpa without packed sequences, a Ray of its own, saving only the LoRA weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from plan.llm import ROOT
from train.data import parquet, rows
from train.reward import REWARDS

RAID = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor")
MODELS = {"4b": "Qwen3-4B-1cfa9a72", "8b": "Qwen3-8B-b968826d"}
SETTINGS = dict(patients=256, plans=8, minibatch=32, epochs=1, steps=50, rank=16, alpha=32, lr=1e-4, length=1500, seed=20261207)
MEMORY = {"4b": dict(micro=8, rollout=0.40), "8b": dict(micro=4, rollout=0.45)}  # sizes that only have to fit the card and do not change the result
PROMPT = 1500  # longest prompt in tokens; tests/test_train.py checks the training patients
JUDGES = 16  # processes that ask the judge


def config(size: str, steps: int, folder: Path, checkpoints: Path, bypass: bool = False, rollout: float | None = None):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf, open_dict

    s, m = SETTINGS, MEMORY[size]
    file = str(folder / "train.parquet")
    settings = dict(
        data=dict(train_files=file, val_files=file, train_batch_size=s["patients"], max_prompt_length=PROMPT, max_response_length=s["length"], shuffle=False, dataloader_num_workers=0),
        actor_rollout_ref=dict(
            model=dict(path=str(RAID / "models" / MODELS[size]), lora_rank=s["rank"], lora_alpha=s["alpha"], target_modules="all-linear", use_remove_padding=False, fused_kernel_options=dict(impl_backend="torch")),
            actor=dict(
                ppo_mini_batch_size=s["minibatch"],  # counts patients: verl multiplies it by rollout.n (trainer_base.py, _update_actor)
                ppo_epochs=s["epochs"],
                use_dynamic_bsz=False,
                ppo_micro_batch_size_per_gpu=m["micro"],
                clip_ratio=0.2,
                data_loader_seed=s["seed"],
                optim=dict(lr=s["lr"], lr_scheduler_type="constant"),
                fsdp_config=dict(param_offload=False, optimizer_offload=False),
            ),
            rollout=dict(name="vllm", load_format="auto", n=s["plans"], temperature=1.0, top_p=1.0, tensor_model_parallel_size=1, gpu_memory_utilization=rollout or m["rollout"], max_model_len=PROMPT + s["length"], log_prob_micro_batch_size_per_gpu=m["micro"], seed=s["seed"]),
            ref=dict(log_prob_micro_batch_size_per_gpu=m["micro"]),
        ),
        algorithm=dict(adv_estimator="grpo", rollout_correction=dict(bypass_mode=bypass)),
        critic=dict(enable=False),
        reward=dict(custom_reward_function=dict(path="pkg://train.reward", name="compute_score"), num_workers=JUDGES),
        trainer=dict(total_epochs=1, total_training_steps=steps, n_gpus_per_node=1, val_before_train=False, save_freq=10, default_local_dir=str(checkpoints), rollout_data_dir=str(folder / "plans"), logger=["console", "file"]),
    )
    extra = dict(
        data=dict(apply_chat_template_kwargs=dict(enable_thinking=False)),
        actor_rollout_ref=dict(model=dict(override_config=dict(attn_implementation="sdpa")), actor=dict(checkpoint=dict(save_lora_only=True))),
        ray_kwargs=dict(ray_init=dict(address="local", num_cpus=32, object_store_memory=8 * 2**30)),
    )
    with initialize_config_module("verl.trainer.config", version_base=None):
        out = OmegaConf.merge(compose("ppo_trainer"), settings)  # an unknown name in `settings` is an error
    with open_dict(out):
        return OmegaConf.merge(out, extra)


def prepare(a: argparse.Namespace, files: tuple[str, ...]) -> tuple[Path, Path]:
    """The folders of a new run, with its settings and the version of the code that ran, also when it was not committed."""
    folder, checkpoints = RAID / "runs/train" / a.name, RAID / "checkpoints/train" / a.name
    if (log := folder / "metrics.jsonl").exists():
        if not a.resume:
            raise SystemExit(f"{folder} holds a run; take another name, or --resume to go on from its last checkpoint")
        log.rename(folder / f"metrics-{time.time():.0f}.jsonl")  # verl begins a new log
    (folder / "judged").mkdir(parents=True, exist_ok=True)
    os.environ |= dict(TRAIN_FOLDER=str(folder), VERL_FILE_LOGGER_PATH=str(folder / "metrics.jsonl"))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    spec = dict(vars(a), settings=SETTINGS, memory=MEMORY[a.size], in_flight=os.environ.get("TRAIN_IN_FLIGHT"), servers=os.environ.get("TRAIN_SERVERS"), commit=commit, sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files})
    (folder / "spec.json").write_text(json.dumps(spec, indent=1))
    for f in files:
        shutil.copy(ROOT / f, folder / f.replace("/", "-"))
    return folder, checkpoints


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--reward", choices=REWARDS, required=True)
    a.add_argument("--size", choices=MODELS, default="4b")
    a.add_argument("--steps", type=int, default=SETTINGS["steps"])
    a.add_argument("--bypass", action="store_true", help="old log-probabilities from the sampler, not computed again")
    a.add_argument("--rollout", type=float, help="share of the card for the sampler, if MEMORY does not fit next to other jobs")
    a.add_argument("--resume", action="store_true", help="go on from the last checkpoint of this run")
    a = a.parse_args()
    os.environ |= dict(TRAIN_REWARD=a.reward, TRAIN_JUDGES=str(JUDGES))
    os.environ.setdefault("TRAIN_IN_FLIGHT", "192")
    folder, checkpoints = prepare(a, ("plan/judge.py", "plan/links.py", "plan/rubric.py", "plan/write.py", "train/data.py", "train/reward.py", "train/grpo.py"))
    parquet(folder / "train.parquet", rows(SETTINGS["patients"] * a.steps, SETTINGS["seed"]))

    from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
    from verl.trainer.ppo.utils import need_critic, need_reference_policy
    from verl.utils.config import validate_config

    c = config(a.size, a.steps, folder, checkpoints, a.bypass, a.rollout)
    validate_config(c, need_reference_policy(c), need_critic(c))
    run_ppo(c, TaskRunnerV1)


if __name__ == "__main__":
    main()
