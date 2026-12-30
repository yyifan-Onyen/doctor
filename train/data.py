"""Training rows for verl: one prompt per row, with the patient card the reward needs."""

from __future__ import annotations

import json
import random
from pathlib import Path

from plan.cases import DEV, cases, patients
from plan.write import prompt


def schedule(ids: list[str], n: int, seed: int) -> list[str]:
    """`n` patients in training order: every patient once per round, in a new order each round."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        out += rng.sample(ids, len(ids))
    return out[:n]


def rows(n: int, seed: int, splits: tuple[str, ...] = DEV) -> list[dict]:
    texts, cards = cases(*splits), {p["id"]: p for s in splits for p in patients(s)}
    return [
        dict(
            prompt=[dict(role="user", content=prompt(texts[i]))],
            data_source="plan",
            reward_model=dict(ground_truth=json.dumps(cards[i])),
            extra_info=dict(index=k, who=i),
        )
        for k, i in enumerate(schedule(sorted(texts), n, seed))
    ]


def parquet(path: Path, table: list[dict]) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(table), path)
    return str(path)
