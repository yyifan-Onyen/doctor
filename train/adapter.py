"""The LoRA weights of a training run in the form that vLLM serves:  python -m train.adapter NAME [STEP]

Takes the last step if none is given, and writes checkpoints/train/NAME/adapter-STEP. The way to use it: LORA=NAME bash scripts/serve.sh up qwen4b, then python -m plan.write qwen4b:NAME untrained
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from train.grpo import MODELS, RAID


def adapter(run: Path, step: int | None = None) -> Path:
    import torch
    from safetensors.torch import save_file

    step = step or int((run / "latest_checkpointed_iteration.txt").read_text())
    at = run / f"global_step_{step}"
    at = at / "actor" if (at / "actor").exists() else at  # SFT has no actor folder
    weights = torch.load(at / "model_world_size_1_rank_0.pt", map_location="cpu", weights_only=False)
    weights = {k.replace(".default.", "."): (v.to_local() if hasattr(v, "to_local") else v).contiguous() for k, v in weights.items() if ".lora_" in k}
    meta = json.loads((at / "lora_train_meta.json").read_text())
    size = next(s for s, m in MODELS.items() if json.loads((RAID / "models" / m / "config.json").read_text())["hidden_size"] == next(iter(weights.values())).shape[1])
    kinds = sorted({k.split(".lora_")[0].rsplit(".", 1)[1] for k in weights})
    out = run / f"adapter-{step}"
    out.mkdir(exist_ok=True)
    save_file(weights, out / "adapter_model.safetensors", metadata={"format": "pt"})
    settings = dict(peft_type="LORA", task_type=meta["task_type"], r=meta["r"], lora_alpha=meta["lora_alpha"], lora_dropout=0.0, bias="none", target_modules=kinds, base_model_name_or_path=str(RAID / "models" / MODELS[size]), inference_mode=True)
    (out / "adapter_config.json").write_text(json.dumps(settings, indent=1))
    (run / "adapter").unlink(missing_ok=True)
    (run / "adapter").symlink_to(out.name)  # the one that is served
    return out


if __name__ == "__main__":
    print(adapter(RAID / "checkpoints/train" / sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None))
