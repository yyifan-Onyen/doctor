"""Check the two independent retrospective graders across all four readings."""
import argparse
from collections import Counter
from pathlib import Path

from . import interpretations as it, reading_audit as ra, seal
from .engine import checksum


def check(part):
    if part == "test":
        assert all(seal.finished(b) for b in it.SIZES)
    prev = seal.read(it.ROOT / (part+".json"))
    cells = seal.read(it.ROOT / (part+"-effects.json"))
    raw = seal.read(ra.ROOT / (part+".json"))
    assert prev["plan"] == checksum(it.definition()) and prev["effects"] == checksum(cells)
    assert raw["plan"] == ra.bind() and ra.SIZES == it.SIZES
    inds = [it.MASKS.index(tuple(x)) for x in ra.FLIPS]
    k = prev["n"] // 20
    worst = []
    for j, b in enumerate(it.SIZES):
        scored = raw["results"][str(b)]
        counts = Counter(tuple(row["scores"][i]["gain"][j] for i in inds) for row in cells)
        assert counts == Counter({tuple(x): n for x, n in scored["histogram"]})
        for first, other in (("source", "aligned"), ("wording", "separate")):
            old = prev["change"][first]
            new = scored["results"][other]
            assert old["erase"][str(b)] == new["first_erasure"]
            assert prev["change"]["withhold"]["erase"][str(b)] == new["first_exclusion"]
            assert old["confirm"][str(b)] == new["minimum_confirmed"]
            choices = [it.effects(row, first, True)[0] for row in cells]
            for side in (0, 1):
                sign = 1-2*side
                losses = sorted((max([0]+[sign*x[j] for x in moves]) for moves in choices), reverse=True)
                total = prev["gain"][j]
                for r, bounds in enumerate(new["envelope"]):
                    if r:
                        total -= sign * losses[r-1]
                    assert bounds[side] == total / (prev["n"] * len(it.SEEDS))
            worst.append("$"+f'{100*new["envelope"][k][0]:+.2f}'+"$")
    title = "development" if part == "dev" else "test"
    text = (r"\paragraph{A fixed budget of changes.}"+"\n"+
            f"On {title} data, allow at most {k} sources to change (5\\% rounded down). "
            "For each size, subtract the largest nonnegative reductions up to this budget. "
            f"Changing both wordings together gives a minimum gap of {worst[0]} points at 4B and "
            f"{worst[2]} at 8B. Permitting a different interpretation of each wording gives "
            f"{worst[1]} and {worst[3]} points. The minimizing sources can differ by size. "
            "We checked the results both by deriving the alternative action from the record and "
            "by taking the answer from the opposite evidence state.\n")
    Path("docs/paper/revisit/reference-budget.tex").write_text(text)
    print(part, prev["n"], k, worst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["dev", "test"])
    check(p.parse_args().split)
