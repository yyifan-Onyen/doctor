"""Final word on which clinician messages reassure. gpt-oss only finds candidates (three questions: the code of the run, a yes/no question and
classes for every sentence); every candidate is then read blind by an annotator, an AI reader that sees the message and three turns before it and
nothing else. Messages that no question picked are not read one by one: none of 170 drawn at random reassured.

A second question is asked for messages that reassure but stand at or after the first message that reviews or plans: do they look back at the
exposure? The manual asks for that ("what did you expect, what happened"), so they are no error.

python -m supervise.readers lists --folder F --names A B --found FILE ... --files SESSIONS ...     blind lists of what nobody has read, with SHARED common ones
python -m supervise.readers parts --folder F --names C --found FILE ... --files SESSIONS ...       blind list for the second question
python -m supervise.readers collect --folder F --names A B C                                       add the answers to RUNS/readers.jsonl
python -m supervise.readers write --found FILE ... --files SESSIONS ...                           RUNS/reassurance-read.jsonl: yes and unsure messages
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from course.measure import exposures
from evolve.episode import relief

from .relabel import inside
from .review import RUNS, ident, sessions

STORE, SHARED = RUNS / "readers.jsonl", 40
CALM, PART = {"yes", "no", "unsure"}, {"review", "exposure", "part unsure"}  # answers to the two questions
REVIEW = re.compile(
    r"\b(?:for the week|this week|next session|before our next|practice (?:plan|task)|what (?:did|do) you (?:learn|take)"
    r"|what you (?:learned|take)|compare|you expected|what (?:really|actually) happened|did you expect|review)\b",
    re.I,
)


def context(turns: list[dict], i: int) -> str:
    return json.dumps([[t["role"], t["text"]] for t in turns[max(0, i - 3) : i + 1]], ensure_ascii=False)


def read() -> dict[str, dict[str, str]]:
    """message with its context -> reader -> yes, no or unsure."""
    out = defaultdict(dict)
    for d in map(json.loads, STORE.open()) if STORE.exists() else ():
        out[d["talk"]][d["reader"]] = d["label"]
    return out


def verdict(given: dict[str, str]) -> str:
    """Readers who disagree make a message unsure. A message that belongs to the review is no error."""
    calm, part = (set(given.values()) & q for q in (CALM, PART))
    word = calm.pop() if len(calm) == 1 else "unsure"
    if word == "no" or part <= {"exposure"}:
        return word
    return "no" if part == {"review"} else "unsure"


def candidates(d: dict, found: list[dict]) -> list[int]:
    some = set(relief(d["turns"])).union(*(f[ident(d)] for f in found))
    return [i for i in inside(d["turns"]) if i in some]


def late(turns: list[dict], some: list[int]) -> list[int]:
    """Those of these messages that may belong to the review."""
    first = None
    for x in exposures(turns):
        for i in range(x["start"] + 1, x["end"]):
            if first is None and turns[i]["role"] == "T" and REVIEW.search(turns[i]["text"]):
                first = i
    return [i for i in some if REVIEW.search(turns[i]["text"]) or first is not None and i >= first]


def agreement(store: dict[str, dict[str, str]]) -> tuple[int, float, float]:
    """Messages read twice or more: number of pairs, share of equal labels, kappa."""
    pairs = [p for g in store.values() for p in combinations([v for v in g.values() if v in CALM], 2)]
    n, same = len(pairs), sum(a == b for a, b in pairs) / max(1, len(pairs))
    count = Counter(x for p in pairs for x in p)
    chance = sum((c / (2 * n)) ** 2 for c in count.values()) if n else 0
    return n, same, (same - chance) / (1 - chance) if chance < 1 else 1.0


def lists(folder: Path, names: list[str], D: list[dict], found: list[dict]) -> None:
    done = {k: g for k, g in read().items() if set(g.values()) & CALM}
    keys = {context(d["turns"], i): None for d in D for i in candidates(d, found)}
    rng = random.Random(len(names))
    todo, old = [k for k in keys if k not in done], [k for k in keys if k in done]
    rng.shuffle(todo)
    common = rng.sample(old, min(SHARED, len(old)))
    for n, name in enumerate(names):
        z = todo[n :: len(names)] + common
        rng.shuffle(z)
        store(folder, name, z)


def parts(folder: Path, names: list[str], D: list[dict], found: list[dict]) -> None:
    done, keys = read(), {}
    for d in D:
        T = d["turns"]
        some = [i for i in candidates(d, found) if set(done[context(T, i)].values()) & CALM != {"no"}]
        keys |= {context(T, i): None for i in late(T, some)}
    z = [k for k in keys if not set(done[k].values()) & PART]
    random.Random(8).shuffle(z)
    for name in names:
        store(folder, name, z)


def store(folder: Path, name: str, z: list[str]) -> None:
    (folder / name).mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_key.json").write_text(json.dumps(z, ensure_ascii=False))
    items = []
    for i, k in enumerate(z):
        *before, last = json.loads(k)
        talk = [("clinician: " if r == "T" else "patient: ") + t for r, t in before]
        items.append({"id": i, "conversation": talk, "last_clinician_message": last[1]})
    (folder / name / "items.json").write_text(json.dumps(items, ensure_ascii=False, indent=0))
    print(name, len(z), "messages")


def collect(folder: Path, names: list[str]) -> None:
    done = read()
    with STORE.open("a") as f:
        for name in names:
            keys = json.loads((folder / f"{name}_key.json").read_text())
            said = json.loads((folder / name / "labels.json").read_text())
            assert len(said) == len(keys), f"{name}: {len(said)} answers for {len(keys)} messages"
            second = "exposure" in {x["label"] for x in said.values()}
            for i, k in enumerate(keys):
                label = said[str(i)]["label"]
                label = "part unsure" if second and label == "unsure" else label
                if name not in done.get(k, {}):
                    f.write(
                        json.dumps({"talk": k, "reader": name, "label": label}, ensure_ascii=False) + "\n"
                    )
    n, same, kappa = agreement(read())
    print(f"{n} pairs of readers on the same message, equal {same:.2f}, kappa {kappa:.2f}")


def given() -> dict[str, tuple[list[int], list[int]]]:
    """session -> indices of the messages that reassure, and of those on which the readers did not agree."""
    file = RUNS / "reassurance-read.jsonl"
    rows = map(json.loads, file.open()) if file.exists() else ()
    return {d["id"]: (d["reassures"], d["unsure"]) for d in rows}


def write(D: list[dict], found: list[dict]) -> None:
    done, c = read(), Counter()
    with (RUNS / "reassurance-read.jsonl").open("w") as f:
        for d in D:
            said = {i: verdict(done[context(d["turns"], i)]) for i in candidates(d, found)}
            c.update(said.values())
            yes, unsure = ([i for i, v in said.items() if v == w] for w in ("yes", "unsure"))
            f.write(json.dumps({"id": ident(d), "reassures": yes, "unsure": unsure}) + "\n")
    print(dict(c), "of", sum(len(inside(d["turns"])) for d in D), "messages")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("lists", "parts", "collect", "write"))
    p.add_argument("--folder", type=Path)
    p.add_argument("--names", nargs="*", default=[])
    p.add_argument("--found", nargs="*", type=Path, default=[], help="files of supervise.relabel")
    p.add_argument("--files", nargs="*", default=[])
    a = p.parse_args()
    if a.what == "collect":
        collect(a.folder, a.names)
    else:
        D = sessions(a.files, "all")
        F = [{x["id"]: x["reassures"] for x in map(json.loads, f.open())} for f in a.found]
        write(D, F) if a.what == "write" else {"lists": lists, "parts": parts}[a.what](
            a.folder, a.names, D, F
        )
