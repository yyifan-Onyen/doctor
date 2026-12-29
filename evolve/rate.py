"""Rating of the talk in one session (CTRS, mean of the items, 0 to 6): what the `ctrs` signal shows and accepts by, and a second measure for all others.

python -m evolve.rate FILE.jsonl ...      writes FILE.ctrs.json next to each file and prints the means
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from course.table import CourseTable
from mgate.judge import CTRS, Judge
from mgate.llm import LLM


async def rated(llm, file: Path, rows: list[dict], gate: asyncio.Semaphore) -> list[dict]:
    """The rows with `ctrs`. The judge reads the words of the session and nothing from the log."""
    store, judge, table = file.with_suffix(".ctrs.json"), Judge(llm, "oss"), CourseTable()
    have = json.loads(store.read_text()) if store.exists() else {}
    key = lambda d: f"{d['start']}|{d['luck']}|{d['seed']}"

    async def one(d):
        turns = [{k: t[k] for k in ("role", "session", "text")} for t in d["turns"]]
        async with gate:
            out = await judge.ctrs(table, turns, d["persona"])
        if len(out) < len(CTRS):
            raise RuntimeError(f"incomplete rating of {key(d)}")
        have[key(d)] = out

    await asyncio.gather(*(one(d) for d in rows if key(d) not in have))
    store.write_text(json.dumps(have))
    return [d | {"ctrs": sum(have[key(d)].values()) / len(CTRS)} for d in rows]


async def main(files):
    llm, gate = LLM(), asyncio.Semaphore(32)
    for f in map(Path, files):
        rows = await rated(llm, f, [json.loads(l) for l in f.open()], gate)
        print(f"{f.stem:24} n {len(rows):3}  CTRS {sum(d['ctrs'] for d in rows) / len(rows):.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
