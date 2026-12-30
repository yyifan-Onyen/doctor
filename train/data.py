"""Training rows for verl: one prompt per row, with what the reward has to know about the patient."""

from __future__ import annotations

import json
import random
from pathlib import Path

from plan.people import cards, texts
from plan.rubric import rubrics
from plan.write import prompt


def schedule(ids: list[str], n: int, seed: int) -> list[str]:
    """`n` patients in training order: every patient once per round, in a new order each round."""
    rng, out = random.Random(seed), []
    while len(out) < n:
        out += rng.sample(ids, len(ids))
    return out[:n]


def rows(n: int, seed: int, split: str = "train") -> list[dict]:
    """The same patients in the same order for every reward. The reward finds the card and the generic items; the model sees the case file only."""
    case, card, items = texts(split), cards(split), rubrics(split)
    assert case.keys() == card.keys() == items.keys(), f"case files, cards and rubrics of {split} do not belong together"
    return [
        dict(
            prompt=[dict(role="user", content=prompt(case[i]))],
            data_source="plan",
            reward_model=dict(ground_truth=json.dumps(dict(card=card[i], items=items[i]))),
            extra_info=dict(index=k, who=i),
        )
        for k, i in enumerate(schedule(sorted(case), n, seed))
    ]


def parquet(path: Path, table: list[dict]) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(table), path)
    return str(path)
