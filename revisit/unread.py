"""Account for censored and nonconforming choices without reinterpreting text.

The primary grade is fixed. For sensitivity analysis we may imagine that
unread responses had an arbitrary option attached. An observed valid letter
is never changed. This needs only the stored output category and length.
"""
import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from . import long_read as lr
from .engine import RUN, cached, column, identity
from .make import load
from .record import LETTERS, grade
from .seal import finished, commit

ROOT = RUN / "decision-missingness"
HERE = Path("docs/paper/revisit")
SCHEDULE = ("thinking", "deliberate", "reason_vote", "reason_mass")
LABEL = ("Native", "Greedy note", "Vote", "Mean mass")


def envelope(blocks):
    # h = observed hit, e = observed error, c = cap, m = missing choice
    assert all(len(x) == 4 and set(x) <= set("hecm") for x in blocks)
    counts = Counter("".join(blocks))
    fixed = blocks.count("hhhh")
    restorations = [x.count("m") + x.count("c") for x in blocks if "e" not in x and x != "hhhh"]
    action = {k: counts[k] for k in "hecm"}
    assert sum(action.values()) == len(blocks) * 4
    return dict(
        decisions=action, groups=len(blocks), fixed=fixed,
        correct_missing=sum(set(x) <= set("hm") for x in blocks),
        correct_capped=sum(set(x) <= set("hc") for x in blocks),
        correct_both=fixed + len(restorations),
        repair_cost=[restorations.count(i) for i in range(1, 5)],
    )


def exhaust():
    for cells in product("hecm", repeat=4):
        d = envelope(["".join(cells)])
        for choices, key in (("", "fixed"), ("m", "correct_missing"),
                             ("c", "correct_capped"), ("cm", "correct_both")):
            outcomes = [[0, 1] if x in choices else [int(x == "h")] for x in cells]
            assert max(int(all(flags)) for flags in product(*outcomes)) == d[key]
    d = envelope(["hhhc", "mmem", "hccm", "mmmm", "hhhh"])
    assert d["repair_cost"] == [1, 0, 1, 1] and d["correct_both"] == 4
    return 256


def audit(b, split):
    if split == "test":
        assert finished(b)
    items = load(split)
    native = cached(b, split, "thinking")
    meta = json.loads(column(b, split, "thinking").with_suffix(".json").read_text())
    assert meta["code"] == identity("revisit/long_read.py") and meta["max_tokens"] == lr.NATIVE
    assert len(native) == meta["n"] == len(items)
    output = {}
    for name, preds in lr.readout(b, split).items():
        if name not in SCHEDULE:
            continue
        stages = ["thinking"] if name == "thinking" else [
            f"reason-{phase}-{j}" for j in (range(1, 4) if name.startswith("reason") else [0])
            for phase in ("long", "choice")]
        calls = [cached(b, split, tag) for tag in stages]
        assert all(len(chunk) == len(items) for chunk in calls)
        states = []
        for row, pred, sample in zip(items, preds, native, strict=True):
            if name == "thinking":
                assert sample["finish"] in ("stop", "length")
                assert not sample["text"] or sample["text"] in LETTERS
                assert 0 < sample["output"] <= lr.NATIVE
                if sample["finish"] == "length":
                    assert pred == -1 and sample["output"] == lr.NATIVE
            verdict = grade(row, pred)
            if not verdict["invalid"]:
                states.append("h" if verdict["hit"] else "e")
            elif name == "thinking" and sample["finish"] == "length":
                states.append("c")
            else:
                states.append("m")
        blocks = []
        for i in range(0, len(items), 4):
            assert len({r["source"] for r in items[i:i+4]}) == 1
            blocks.append("".join(states[i:i+4]))
        v = envelope(blocks)
        accuracy = lr.decision_stats(items, preds)
        assert v["fixed"] == accuracy["groups"]
        assert v["decisions"]["h"] == round(len(items) * accuracy["hit"])
        assert sum(v["decisions"][k] for k in ("m", "c")) == round(len(items) * accuracy["invalid"])
        v["outputs"] = sum(y["output"] for responses in calls for y in responses)
        v["inputs"] = sum(y["input"] for responses in calls for y in responses)
        v["files"] = {tag:identity(str(column(b, split, tag))) for tag in stages}
        output[name] = v
        print(split, b, name, v["decisions"], v["fixed"], v["correct_missing"],
              v["correct_both"], round(v["outputs"] / len(items), 2), flush=True)
    assert set(output) == set(SCHEDULE)
    return output


def write_table(data, split):
    lines = [
        r"\begin{table*}[t]\centering\small",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrrrr@{}}\toprule",
        r"& & \multicolumn{4}{c}{Individual decisions} & \multicolumn{3}{c}{Complete sets} & \\",
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
        r"Size & Procedure & Right & Wrong & Cap & Missing & Strict & + Missing & + Both & Tokens\\\midrule",
    ]
    for b in (4, 8):
        if b == 8:
            lines.append(r"\addlinespace")
        for name, label in zip(SCHEDULE, LABEL, strict=True):
            v = data[str(b)][name]
            n = v["groups"]
            numbers = [v["decisions"][k] for k in "hecm"] + [v[k] for k in ("fixed", "correct_missing", "correct_both")]
            line = [str(b) + "B" if name == "thinking" else "", label, *(f"{x:,}" for x in numbers)]
            line.append(f"{v['outputs'] / (4 * n):,.1f}")
            lines.append(" & ".join(line) + r"\\")
    lines.extend([
        r"\bottomrule\end{tabular*}",
        r"\caption{" + ("Development" if split == "dev" else "Evaluation") +
        f" decisions on {n*4:,} interviews in {n:,} sets. " +
        r"Cap counts native responses reaching the length limit. Missing includes other unreadable decisions. "
        r"The last two set counts are upper bounds if every missing choice, then every missing or capped choice, "
        r"could be supplied correctly. An observed option is held fixed even when wrong. "
        r"Tokens count generated tokens per interview across all calls to a procedure.}",
        r"\label{tab:unread}\end{table*}",
    ])
    (HERE / "unread-results.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    a = p.parse_args()
    design = dict(source=identity(__file__), reader=identity("revisit/long_read.py"),
                  sizes=[4, 8], rules=SCHEDULE, patterns=exhaust())
    path = ROOT / "design.json"
    assert path.exists() or a.part == "dev"
    commit(path, design)
    data = {str(b):audit(b, a.part) for b in (4, 8)}
    commit(ROOT / (a.part + ".json"), data)
    write_table(data, a.part)
