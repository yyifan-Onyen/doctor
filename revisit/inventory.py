"""Read-only progress report and checks of the last-question registration.

The report never scores a prediction, authorizes an evaluation or writes
a lock. Presence counts apply to work in progress. Only --verify replays
the seal and completed evaluation receipts.
"""
import argparse
from collections import Counter
import json

from drsi.scope import validate
from . import seal as s


def row_count(path):
    with path.open("rb") as handle:
        return sum(1 for _ in handle)


def inventory(b, verify):
    assert __debug__ and b in s.SIZES
    validate()
    for model in (b, "mistral", "oss120"):
        s.attest(model)
    phases = s.axes(b, s.margins.selections(b))
    outputs = list(s.outputs(b))
    missing = []
    done = {}
    feedback = Counter()
    for path in outputs:
        if not path.exists():
            missing.append(str(path.relative_to(s.RUN)))
            continue
        if path.suffix != ".json":
            continue
        data = s.read(path)
        if "feedback" in data:
            assert 0 < data["feedback"] <= s.LIMIT, path
        if path.name != "done.json":
            continue
        assert data["steps"] == 128 and data["feedback"] == s.LIMIT, path
        if verify:
            assert s.weights(data["adapter"]) == data["weights"], path
        done[path.parent.name] = data["weights"]
        feedback[path.parent.name.split("-")[0]] += data["feedback"]
    development = {}
    test = {}
    for split, entries in phases.items():
        present, total = 0, 0
        for tag, name in entries.items():
            path = s.column(b, split.replace("test", "dev"), tag)
            meta = path.with_suffix(".json")
            if not path.exists() or not meta.exists():
                continue
            info = s.read(meta)
            assert info.get("adapter", "base") == (done[name] if name else "base"), path
            if verify:
                assert info["n"] == row_count(path), path
            present += 1
            total += info["n"]
        development[split] = dict(expected=len(entries), present=present, records=total)
        actual = {p.stem for p in s.column(b, split, "base").parent.glob("*.jsonl")}
        assert actual <= entries.keys()
        test[split] = dict(expected=len(entries), present=len(actual))
    locked = (s.ROOT / f"seal-{b}.json").exists()
    complete = (s.ROOT / f"complete-{b}.json").exists()
    if not locked:
        assert not complete and not any(x["present"] for x in test.values())
    if verify and locked:
        s.registry(b)
    if verify and complete:
        assert s.finished(b)
    gate = not missing and all(x["present"] == x["expected"] for x in development.values())
    if locked:
        assert gate
    return dict(size=b, adapters=len(done), selected=21, feedback=feedback,
                prerequisites=len(outputs), missing=missing, development=development,
                test=test, locked=locked, complete=complete, prerequisites_present=gate,
                records_checked=verify)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--details", action="store_true")
    args = ap.parse_args()
    data = [inventory(b, args.verify) for b in s.SIZES]
    if args.details:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    for row in data:
        print(f"{row['size']}B   adapters {row['adapters']}/{row['selected']}   "
              f"missing files {len(row['missing'])}/{row['prerequisites']}   "
              f"sealed {row['locked']}   receipt {row['complete']}")
        for k, d in row["development"].items():
            t = row["test"][k]
            print(f"     {k:10s} dev {d['present']:3d}/{d['expected']}   "
                  f"test {t['present']:3d}/{t['expected']}")
        print("     training feedback", dict(row["feedback"]))
    print("Verification includes existing sealed receipts." if args.verify
          else "Presence counts only. Use --verify to audit completed receipts.")


if __name__ == "__main__":
    main()
