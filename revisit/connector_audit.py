"""Exploratory analysis of already observed sentence-pair banks.

All thresholds are determined by ordinal distances, without test sources.
This file never inspects the clinical interview holdout. Whole-passage
fallback uses exactly the original pair of stored scores for each key.
"""
import argparse

from . import connector as c
from . import link_author as source, link_diverse as separate, link_transfer as together
from . import seal
from .engine import checksum, identity, RUN
from .record import passages

ROOT = RUN / "anchor-distance"
RULES = dict(unique=("unique", True, True), short=("short", False, True),
             stable=("short", True, True), together=("agree", True, True),
             minimal=("short", True, False))
FILES = {"separate": separate.ROOT, "joint": together.FOLDER}


def plan():
    return dict(code={k:identity("revisit/"+k+".py") for k in
                      ("connector", "connector_audit", "link_transfer", "link_diverse", "link_join",
                       "policy", "record", "link_author", "test_connector")},
                data={k:{d:identity(str(folder / (d + ".json"))) for d in
                            ("corpus", "reader-4", "reader-8", "audited")} for k,folder in FILES.items()},
                scores="four decisions correct, hidden names, two whole readings on abstention",
                rules={k:list(v) for k,v in RULES.items()}, unit="one key", label="exploratory")


def guess(key, args):
    t = source.turn(key)
    e = passages(t.opening, t.response)
    return c.decode(e.key, e.items, e.marks, *args)


def analyze(row, readers, checked):
    result = dict(index=row["raw"], reviewed=checked)
    texts = [source.transform(row["key"], *pair) for pair in c.CHANGES]
    expected = [row["a"] ^ row["b"] ^ u ^ v for u,v in c.CHANGES]
    declared = tuple(sorted(source.SHAPES))
    order = [c.act(c.prepare(text, source.ITEMS, source.COLORS), declared) for text in texts]
    original = together.expressions(row)
    fallback = {str(b): [z.predictions(r)["twice"][0] for z in original] for b,r in readers.items()}
    result["known"] = int(order == expected)
    result["twice"] = {b:int(lab == expected) for b,lab in fallback.items()}
    result["values"] = {}
    for name, rule in RULES.items():
        guesses = [guess(text, rule) for text in texts]
        accepted = [x is not None for x in guesses]
        correct = [x is not None and x[0] == declared for x in guesses]
        if rule[1] and any(correct):
            assert all(correct)
        if name == "unique":
            assert all(bool(x.edges) == v for x, v in zip(original, accepted, strict=True))
        bit = [x[1] if x else -1 for x in guesses]
        for i, success in enumerate(correct):
            if success:
                assert bit[i] == order[i]
        summary = dict(full=int(all(accepted)), recovery=int(all(correct)),
                       wrong=int(any(w and not z for w,z in zip(accepted,correct,strict=True))),
                       pure=int(bit == expected), predictions=bit, active=sum(accepted))
        for b, val in fallback.items():
            final = [x if x != -1 else v for x, v in zip(bit,val,strict=True)]
            summary[b] = int(final == expected)
            if name == "unique":
                baseline = [q.predictions(readers[int(b)])["parallel"][0] for q in original]
                assert baseline == final
        result["values"][name] = summary
    return result


def totals(rows):
    n = len(rows)
    result = {"n":n, "known":sum(z["known"] for z in rows)}
    result["twice"] = {b:sum(z["twice"][b] for z in rows) for b in ("4", "8")}
    for key in RULES:
        x = [z["values"][key] for z in rows]
        nums = {k:sum(z[k] for z in x) for k in ("full", "recovery", "wrong", "pure", "4", "8", "active")}
        nums["calls"] = 2 * (4*n - nums["active"]) / (4*n) if n else None
        result[key] = nums
    return result


def report():
    registration = seal.read(ROOT / "plan.json")
    assert registration == plan()
    for origin, folder in FILES.items():
        raw = seal.read(folder/"corpus.json")["rows"]
        old = seal.read(folder/"audited.json")
        reviewed = old["audit"]["approved"]
        assert len(raw) == len(reviewed) and not set(reviewed) - {0,1}
        readers = {b:seal.read(folder/f"reader-{b}.json")["scores"] for b in (4,8)}
        rows = [analyze(r, readers, s) for r,s in zip(raw,reviewed,strict=True)]
        totals_by = dict(all=totals(rows), checked=totals([r for r in rows if r["reviewed"]]))
        for group, data in totals_by.items():
            print(origin, group, data["n"], "supplied order", data["known"], "twice", data["twice"])
            if data["n"]:
                for rule in RULES:
                    print(rule, *(data[rule][k] for k in ("full","recovery","wrong","pure","4","8")))
        seal.commit(ROOT / f"{origin}.json",
                    dict(plan=checksum(registration),summary=totals_by,records=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("register","run"))
    args = parser.parse_args()
    if args.task == "register":
        d = plan()
        seal.commit(ROOT / "plan.json", d)
        print(checksum(d))
    else:
        report()
