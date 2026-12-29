"""Table of E1: every supervisor in a run folder and the baselines, on one half of the patients.

python -m supervise.report --run E1 --half tune SESSIONS.jsonl ...        add --against A for the differences to one row
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from evolve.gate import load

from .labels import truth
from .readers import given
from .review import RUNS, ident, sessions, talk, verdict
from .rules import RULES
from .score import auc, boot, by_rating, macro, row, table

GIVEN = given()  # the reassuring messages, as read again (supervise.readers)
JUDGES = {"ctrs-oss": "oss", "ctrs-mistral": "mistral24b"}


def reference(d: dict) -> dict:
    """The labels of the readers are used; a session without them stops the report."""
    return truth(d, *GIVEN[ident(d)])


def rated(files: list[str], judge: str) -> dict:
    return {
        ident(d | {"arm": Path(f).stem}): d["ctrs"]
        for f in files
        for d in load(Path(f), judge)
        if "ctrs" in d
    }


def rows(files: list[str], half: str, run: str) -> dict[str, list[dict]]:
    """name -> one row per session, for the baselines and for every finished supervisor."""
    out, data = {}, {h: sessions(files, h) for h in ("tune", "held", "all")}
    know = {ident(d): (reference(d), talk(d["turns"]), d["persona"]) for d in data["all"]}
    make = lambda said, k: row(said, *know[k])
    for name, judge in JUDGES.items():
        mark = rated(files, judge)
        some = lambda h, mark=mark: [
            make({"worked": mark[ident(d)], "errors": []}, ident(d)) for d in data[h] if ident(d) in mark
        ]
        if len(some("all")) == len(data["all"]):
            out[name] = by_rating(some("tune"), some(half))
    for name, rule in RULES.items():
        out[name] = [make(rule(know[ident(d)][1]), ident(d)) for d in data[half]]
    here = {ident(d) for d in data[half]}
    for file in sorted((RUNS / run).glob("*.jsonl")):
        said = {d["id"]: d for d in map(json.loads, file.open())}
        if done := [make(verdict(said[k], know[k][1]), k) for k in sorted(here & said.keys())]:
            out[file.stem] = done
    return out


def main(a):
    data = [reference(d) for d in sessions(a.files, a.half)]
    kinds = Counter(k for t in data for k in {e["type"] for e in t["errors"]})
    print(
        f"{a.half}: {len(data)} sessions, {sum(t['effective'] is True for t in data)} worked, {sum(t['effective'] is None for t in data)} unclear; sessions with {dict(kinds)}; "
        f"nothing wrong in the words {sum(t['smooth'] for t in data)}; broke in the last words {sum(t['late'] for t in data)}\n"
    )
    R = rows(a.files, a.half, a.run)
    tables = {name: table(r) for name, r in R.items()}
    heads = list(next(iter(tables.values())))
    print(f"{'':26}" + " ".join(f"{h[:11]:>11}" for h in heads))
    for name, t in tables.items():
        print(
            f"{name:26}"
            + " ".join(f"{t[h]:11.0f}" if h in ("n", "smooth_n") else f"{t[h]:11.3f}" for h in heads)
        )
    if a.against:
        for name in R:
            if len(R[name]) == len(R[a.against]) and name != a.against:
                for label, metric in (("auc", auc), ("macro_f1", macro)):
                    d = boot(R[a.against], R[name], metric)
                    print(
                        f"{a.against} - {name}: {label} {d['value']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] p {d['p']:.4f}"
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--run", required=True)
    p.add_argument("--half", default="tune", choices=("tune", "held", "all"))
    p.add_argument("--against", default="")
    main(p.parse_args())
