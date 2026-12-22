"""Evaluate a run's prespecified checkpoints from the end of the controller's list, through another server.

Calls the controller's own ``evaluate`` (cached per split and name, same inputs record), skipping names
that already have an output or whose checkpoint does not exist yet. The controller later finds the
outputs and skips them. Test uses exactly the controller's test list.

    DRSI_RUN=grounded-qwen3-1p7b DRSI_SOCKET_RUN=srv-1p7b3 bash drsi/grounded/gpu_job.sh evalhelper dev test
"""
import sys
from . import study


def names(split):
    out = [(n, None, mode, role) for n, mode, role in study.BASELINES]
    for key in study.keys():
        rep, r, arm = key
        if split == "test" and (arm == "static" or study.VARIANT != "rsi") and r < study.ROUNDS - 1:
            continue
        name = study.model_name(key)
        out.append((name, name, "plain", "doctor"))
        if split == "test" and study.VARIANT == "rsi" and arm == "on" and r == study.ROUNDS - 1:
            out.append((name + "-card", name, "card", "doctor"))
    return out


def main():
    study.freeze()
    for split in sys.argv[1:]:
        for name, ckpt, mode, role in reversed(names(split)):
            if (study.OUT / split / f"{name}.json").exists():
                continue
            adapter = None
            if ckpt:
                record = study.CHECKPOINT / f"{ckpt}.json"
                if not record.exists():
                    continue
                adapter = study.read(record)["adapter"]
            study.evaluate(split, name, adapter, mode=mode, role=role)


if __name__ == "__main__":
    main()
