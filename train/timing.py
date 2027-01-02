"""Where the time of a run goes:  python -m train.timing NAME

Plans are judged while others are still being sampled, so `gen` of verl holds both. Per step: sampling = gen without the wait for the judge after the last plan was written.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def lines(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open() if l.strip()]


def steps(metrics: list[dict], judged: list[dict], per_step: int, plans: int = 8) -> list[dict]:
    out = []
    t = lambda k: d.get(f"timing_s/{k}", 0.0)
    for m in metrics:
        d = m["data"]
        mine = sorted((j for j in judged if j["index"] // per_step == m["step"] - 1), key=lambda j: j["start"])[-per_step * plans :]  # a step done again after --resume counts once
        if not mine or "timing_s/step" not in d:
            continue
        first, last, end = min(j["start"] for j in mine), max(j["start"] for j in mine), max(j["end"] for j in mine)
        n = len(mine)
        out.append(
            dict(
                step=m["step"],
                plans=n,
                total=t("step"),
                sampling=t("gen") - (end - last),
                wait_for_judge=end - last,
                judge_busy=end - first,
                old_log_prob=t("old_log_prob"),
                update=t("update_actor"),
                weights=t("update_weights"),
                save=t("save_checkpoint"),
                reward=sum(j["score"] for j in mine) / n,
                breaks=sum(j.get("breaks", 0) for j in mine) / n,  # not known in a run with the Rubric reward
                feeds=sum(j.get("feeds", 0) for j in mine) / n,
                unread=sum(not j["read"] for j in mine),
                words=sum(j["words"] for j in mine) / n,
                judge_tokens=sum(j["tokens_out"] for j in mine) / n,
                judge_speed=sum(j["tokens_out"] for j in mine) / (end - first),
            )
        )
    return out


if __name__ == "__main__":
    from train.grpo import RAID, SETTINGS

    folder = RAID / "runs/train" / sys.argv[1]
    for s in steps(list({m["step"]: m for f in sorted(folder.glob("metrics*.jsonl"), key=lambda f: f.stat().st_mtime) for m in lines(f)}.values()), [j for f in (folder / "judged").glob("*.jsonl") for j in lines(f)], SETTINGS["patients"], SETTINGS["plans"]):
        print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
