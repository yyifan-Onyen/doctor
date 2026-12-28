"""Score the literal full-option sensitivity panel with the original estimands."""
from argparse import ArgumentParser
from functools import lru_cache
import math
import numpy as np

from . import echo_check as design, ordinary_memory as controls
from . import recall_modes as model, recall_stats as stats, seal, swap_state
from .engine import cached, checksum, choose, column, identity, MODELS


@lru_cache(None)
def queries():
    assigned = design.selected()
    assert assigned["available"]
    # A single candidate set. The original grid deduplicates exact strings.
    return model.grid(swap_state.corpus("reserve"), {k: assigned["frames"] for k in model.VIEWS})


def manifest(b):
    files = {}
    for name, questions in queries().items():
        path = column(b, design.PRED, name)
        alphabet = controls.letters(name)
        record = dict(adapter="base", alphabet=alphabet, limit=1, temperature=0, trial=0,
                      model=str(MODELS[b]), digest=checksum(questions), n=len(questions),
                      unique=len(set(questions)), renderer=identity("drsi/chat.py"),
                      engine=identity("revisit/engine.py"))
        assert seal.read(path.with_suffix(".json")) == record and record["n"] == record["unique"]
        replies = cached(b, design.PRED, name)
        assert len(replies) == len(questions)
        for reply in replies:
            scores = reply["score"]
            assert len(scores) == len(alphabet) and all(map(math.isfinite, scores))
            assert not reply["memoized"] and reply["finish"] == "menu"
            assert reply["text"] == alphabet[choose(scores)]
        files[name] = dict(file=identity(path), meta=checksum(record), n=len(questions))
    return dict(size=b, plan=design.verify(), panel=checksum(design.selected()), files=files)


def done(b):
    receipt = manifest(b)
    seal.commit(design.OUT / f"predicted-{b}.json", receipt)
    print(b, checksum(receipt))


def size(b, stamp):
    roster = design.selected()["frames"]
    actions, initial = stats.openings(b)
    records = swap_state.corpus("reserve")
    assert all(v.shape[1] == 3072 == len(records) for v in actions.values())
    lookup = {}
    for name, prompts in queries().items():
        replies = cached(b, design.PRED, name)
        lookup.update({(name, p): r["score"] for p, r in zip(prompts, replies, strict=True)})
    scores, sources, regrets = [], [], []
    for i, spec, prompts in model.examples(records, roster):
        low = 4*i
        start = {k: x[:, low:low+4] for k, x in actions.items()}
        forecast, loss = stats.score_reply(prompts, lambda k, p: lookup[k, p])
        local = {(w-low, v): x for (w, v), x in forecast.items()}
        scores.append(stats.evaluate(records[low:low+4], start, local, spec["state"]))
        regrets.extend(loss)
        sources.append(i)
    assert len(set(sources)) == len(roster) == len(sources) >= 32
    cube = np.stack(scores)
    assert cube.shape == (len(roster), len(stats.TRAVEL), len(model.COLUMNS), len(stats.METRICS), 2)
    assert np.array_equal(cube[:, :, 6], cube[:, :, 9])
    assert (cube[..., 0] <= cube[..., 1]+1.e-10).all()
    blocks = cube.reshape((-1,8,*cube.shape[1:])).sum(1)
    assert (blocks.sum(0)[..., 1] > 0).all()
    record = dict(stage=stamp, size=b, initial=initial, groups=sources, blocks=blocks.tolist(),
                  regret=list(map(float, regrets)), full=cube[..., 1, 0].tolist())
    seal.commit(design.OUT / f"readout-{b}.json", record)
    return record


def run():
    chosen = design.selected()
    if not chosen["available"]:
        report = dict(panel=checksum(chosen), estimates=None, n=len(chosen["frames"]))
    else:
        files = []
        for b in stats.SIZES:
            doc = manifest(b)
            assert doc == seal.read(design.OUT / f"predicted-{b}.json")
            files.append(checksum(doc))
        entries = [size(b, checksum(files)) for b in stats.SIZES]
        assert entries[0]["groups"] == entries[1]["groups"]
        blocks = np.array([entry["blocks"] for entry in entries]).swapaxes(0,1)
        estimates = stats.estimate(blocks)
        for k, v in estimates["contrasts"]["main"]["values"].items():
            print(k, v)
        report = dict(panel=checksum(chosen), n=len(chosen["frames"]), inputs=[checksum(r) for r in entries],
                      estimates=estimates, paths=stats.PATHS, metrics=stats.METRICS)
    seal.commit(design.OUT / "analysis.json", report)
    return checksum(report)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("action", choices=("analyze",))
    p.parse_args()
    print(run())
