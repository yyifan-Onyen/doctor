"""Public ShARC decision data. Models only see Turn; grading is separate.

No source address, tree or utterance identifier, answer, hidden evidence or
alternative utterance is exposed. In particular, signed branches of a turn
are created by editing its own last feedback, never by finding a sibling in
an evaluation collection. Release and licensing are in docs/exps/revisit/.
"""

import argparse
import json
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache

import numpy as np

from .engine import RAID, checksum, identity
from .seal import commit

URL = "https://sharc-data.github.io/data/sharc1-official.zip"
PAGE = "https://sharc-data.github.io/data.html"
LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"
SHA = "72dca3f4f3ba73b1d796b40e952a80d53cd2011ef90b2168b8bcaa818f5edd1e"
ARCHIVE = RAID / "downloads" / "sharc" / "sharc1-official.zip"
ROOT = RAID / "runs" / "sharc-branches"
SAVE = RAID / "checkpoints" / "sharc-branches"
LABELS = ("Yes", "No", "More", "Irrelevant")
SIZES = (4, 8)
TRIALS = (27, 37, 47)
LETTERS = "ABCD"


@dataclass(frozen=True)
class Turn:
    rule: str
    question: str
    scenario: str
    history: tuple[tuple[str, str], ...]

    def branch(self, reply):
        """Set the final public response. Do not consult any other turn."""
        assert self.history and reply in ("Yes", "No")
        return replace(self, history=(*self.history[:-1], (self.history[-1][0], reply)))

    def without(self):
        return replace(self, history=())

    def observed(self):
        assert self.history
        return ("Yes", "No").index(self.history[-1][1])


@dataclass(frozen=True)
class Example:
    turn: Turn
    outcome: int
    question: str
    uid: str
    tree: str
    source: str


def follow(value, role):
    # Both spellings occur in ShARC releases. Never use evidence.
    keys = (f"follow_up_{role}", f"followup_{role}")
    assert sum(k in value for k in keys) == 1
    return next(value[k] for k in keys if k in value)


def convert(row):
    moves = tuple((follow(x, "question"), follow(x, "answer")) for x in row["history"])
    assert all(reply in LABELS[:2] for _, reply in moves)
    turn = Turn(row["snippet"], row["question"], row["scenario"], moves)
    assert all(isinstance(s, str) for s in (turn.rule, turn.question, turn.scenario))
    answer = row["answer"]
    target = LABELS.index(answer) if answer in LABELS else 2
    assert answer and (target != 2 or answer != "More")
    return Example(turn, target, answer if target == 2 else "", row["utterance_id"],
                   row["tree_id"], row.get("source_url", ""))


@lru_cache(None)
def records(part):
    if part == "test":
        from .sharc_lock import verify
        verify()
    else:
        assert part in ("train", "dev")
    assert identity(ARCHIVE) == SHA
    with zipfile.ZipFile(ARCHIVE) as pack:
        raw = json.loads(pack.read(f"sharc1-official/json/sharc_{part}.json"))
    result = tuple(map(convert, raw))
    assert len(result) == len({x.uid for x in result})
    if part != "test":
        assert len(result) == {"train": 21890, "dev": 2270}[part]
    return result


def public(part):
    return tuple(x.turn for x in records(part))


def metadata(part):
    rows = records(part)
    return dict(split=part, release=SHA, n=len(rows), turns=checksum([asdict(x.turn) for x in rows]),
                order=checksum([x.uid for x in rows]))


def siblings(rows):
    """Exact matches, solely for training or stratified scoring.

    Duplicates of the same public turn count once within a paired test,
    provided their actions agree. Keep every row in four-way accuracy.
    No inaccessible metadata is necessary to form a candidate pair.
    """
    groups = defaultdict(lambda: [[], []])
    for i, r in enumerate(rows):
        if r.turn.history:
            groups[r.turn.branch("Yes")][r.turn.observed()].append(i)
    clean, mixed = [], []
    for pair in groups.values():
        if not all(pair):
            continue
        if any(len({rows[i].outcome for i in branch}) > 1 for branch in pair):
            mixed.append(pair)
        else:
            left, right = pair[0][0], pair[1][0]
            assert rows[left].turn.branch("No") == rows[right].turn
            clean.append((left, right))
    return clean, mixed


def counts(rows):
    pairs, conflict = siblings(rows)
    hist = Counter((rows[i].outcome, rows[j].outcome) for i, j in pairs)
    return dict(rows=len(rows), unique=len({x.turn for x in rows}), tree=len({x.tree for x in rows}),
                pages=len({x.source for x in rows}), labels=[sum(x.outcome == j for x in rows) for j in range(4)],
                histories=sum(bool(x.turn.history) for x in rows), pairs=len(pairs), ambiguous=len(conflict),
                same=sum(n for (u, v), n in hist.items() if u == v),
                matrix=[[hist[i, j] for j in range(4)] for i in range(4)])


def table(observed, predicted):
    y, z = map(np.asarray, (observed, predicted))
    assert y.shape == z.shape and y.ndim == 1
    assert set(y) == set(range(4)) and set(z) <= set(range(4))
    return np.bincount(4*y + z, minlength=16).reshape(4, 4)


def metrics(rows, predicted):
    y = np.array([r.outcome for r in rows])
    z = np.asarray(predicted)
    confusion = table(y, z)
    diag = np.diag(confusion)
    per_label = diag / confusion.sum(axis=1)
    pairs, _ = siblings(rows)
    ids = np.array(pairs, dtype=np.int64).reshape(-1, 2)
    a = (y[ids] == z[ids]).all(axis=1)
    flip = y[ids[:, 0]] != y[ids[:, 1]]
    ask = ((y[ids] == 2).sum(axis=1) == 1)
    move = z[ids[:, 0]] != z[ids[:, 1]]

    def average(x):
        return float(x.mean()) if len(x) else None

    subset = {}
    for k, mask in {"all": np.ones(len(ids), dtype=bool), "change": flip, "stable": ~flip, "ask": ask}.items():
        subset[k] = dict(n=int(mask.sum()), solved=int(a[mask].sum()), accuracy=average(a[mask]),
                         turns=average(y[ids[mask]] == z[ids[mask]]), change=average(move[mask]))
    ans = dict(micro=float(diag.sum() / confusion.sum()), macro=float(per_label.mean()),
               recall=per_label.tolist(), confusion=confusion.tolist(), pairs=subset,
               ask_vs_stop=float(((y == 2) == (z == 2)).mean()))
    assert ans["micro"] == float((y == z).mean())
    return ans


def check():
    assert identity(ARCHIVE) == SHA
    info = dict(url=URL, page=PAGE, attribution="Saeidi et al., EMNLP 2018",
                license=LICENSE, sha=SHA, loader=identity(__file__))
    for part in ("train", "dev"):
        rows = records(part)
        for x in rows:
            if x.turn.history:
                assert x.turn.branch(LABELS[x.turn.observed()]) == x.turn
                assert x.turn.branch("Yes").branch("No") == x.turn.branch("No")
        summary = counts(rows)
        assert metrics(rows, [x.outcome for x in rows])["micro"] == 1
        assert metrics(rows, [0]*len(rows))["macro"] == 0.25
        info[part] = dict(meta=metadata(part), counts=summary)
        print(part, summary, flush=True)
    for k in ("source", "tree", "uid"):
        assert not {getattr(x, k) for x in records("train")} & {getattr(x, k) for x in records("dev")}
    assert not set(public("train")) & set(public("dev"))
    commit(ROOT / "dataset.json", info)
    print("data", checksum(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check",))
    p.parse_args()
    check()

