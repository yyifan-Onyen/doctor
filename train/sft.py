"""The SFT baseline (GOAL.md 4.1) on one card: imitate the plans that gpt-oss-20b wrote with the manual (plan/references.py). Start it with scripts/train.sh GPU NAME --sft.

Same LoRA, learning rate, plans per update and number of updates as GRPO, with verl's own SFT trainer. Only the data class is ours: verl puts every message through the chat template on its own,
and then the empty <think></think> that Qwen3 gets when thinking is off is missing in training but there when plans are written.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from plan.people import texts
from plan.references import references
from plan.write import prompt
from train.data import parquet
from train.grpo import MEMORY, MODELS, PROMPT, RAID, SETTINGS, prepare

UPDATES = SETTINGS["patients"] // SETTINGS["minibatch"] * SETTINGS["epochs"]  # GRPO updates per step
BATCH = SETTINGS["minibatch"] * SETTINGS["plans"]  # plans per update


def tokens(tokenizer, case_prompt: str, plan: str) -> tuple[list[int], list[int]]:
    """The prompt exactly as it is given for sampling, and the plan with the sign that ends it."""
    start = tokenizer.apply_chat_template([dict(role="user", content=case_prompt)], add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tokenizer(start, add_special_tokens=False).input_ids, tokenizer(plan, add_special_tokens=False).input_ids + [tokenizer.eos_token_id]


class Plans:
    """One case file and one reference plan per row; only the plan is learned. Plans longer than the model may write are left out."""

    def __init__(self, parquet_files, tokenizer, config, processor=None, max_samples=-1):
        import pyarrow.parquet as pq

        pairs = [tokens(tokenizer, r["prompt"], r["plan"]) for f in ([parquet_files] if isinstance(parquet_files, str) else parquet_files) for r in pq.read_table(f).to_pylist()]
        self.rows = [(q, a) for q, a in pairs if len(a) <= SETTINGS["length"]]
        print(f"{len(self.rows)} reference plans, {len(pairs) - len(self.rows)} too long")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        import torch

        q, a = self.rows[i]
        return dict(input_ids=torch.tensor(q + a), position_ids=torch.arange(len(q) + len(a)), loss_mask=torch.tensor([0] * len(q) + [1] * len(a)))


def config(size: str, updates: int, file: str, checkpoints: Path):
    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf, open_dict

    s = SETTINGS
    settings = dict(
        data=dict(train_files=file, train_batch_size=BATCH, micro_batch_size_per_gpu=MEMORY[size]["micro"], use_dynamic_bsz=False, max_length=PROMPT + s["length"], num_workers=0, custom_cls=dict(path="pkg://train.sft", name="Plans")),
        model=dict(path=str(RAID / "models" / MODELS[size]), lora_rank=s["rank"], lora_alpha=s["alpha"], target_modules="all-linear", use_remove_padding=False, use_fused_kernels=True, fused_kernel_options=dict(impl_backend="torch")),  # as in GRPO; same loss, 80 instead of 139 seconds per update
        engine=dict(param_offload=False, optimizer_offload=False, seed=s["seed"]),
        optim=dict(lr=s["lr"], lr_scheduler_type="constant"),
        trainer=dict(total_epochs=1000, total_training_steps=updates, save_freq=10 * UPDATES, default_local_dir=str(checkpoints), logger=["console", "file"], resume_mode="auto", project_name="sft", experiment_name=checkpoints.name),
    )
    extra = dict(model=dict(override_config=dict(attn_implementation="sdpa")), checkpoint=dict(save_lora_only=True))
    with initialize_config_module("verl.trainer.config", version_base=None):
        out = OmegaConf.merge(compose("sft_trainer_engine"), settings)  # an unknown name in `settings` is an error
    with open_dict(out):
        return OmegaConf.merge(out, extra)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("--sft", action="store_true", required=True)
    a.add_argument("--size", choices=MODELS, default="4b")
    a.add_argument("--steps", type=int, default=SETTINGS["steps"], help=f"steps of GRPO; {UPDATES} updates each")
    a.add_argument("--resume", action="store_true", help="go on from the last checkpoint of this run")
    a = a.parse_args()
    folder, checkpoints = prepare(a, ("plan/write.py", "train/data.py", "train/grpo.py", "train/sft.py"))
    case = texts("train")
    file = parquet(folder / "train.parquet", [dict(who=r["who"], prompt=prompt(case[r["who"]]), plan=r["plan"]) for r in references("train")])
    os.environ |= dict(RANK="0", LOCAL_RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1")
    from verl.trainer.sft_trainer import run_sft

    run_sft(config(a.size, a.steps * UPDATES, file, checkpoints))


if __name__ == "__main__":
    main()
