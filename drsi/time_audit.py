"""Collect physical-card intervals for completed formal training cells.

Use the clock interval of each recorded trainer invocation. Coverage32
stores runtime but no explicit finish time, so report it separately, outside
the union. Inference, setup and preflight work are separate from this cohort.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product

from drsi.card_intervals import inventory, sampled, checks
from revisit import seal
from revisit.engine import RUN, identity
from revisit.search import SEEDS, SIZES

FILES = RUN / "accounting"
COHORT = ("sft", "grpo", "ppo", "sft-fused", "grpo-fused", "sft-target", "grpo-target")


def names():
    for b, key, t in product(SIZES, COHORT, SEEDS):
        base, sep, tag = key.partition("-")
        yield b, key, t, f"{base}-{b}-{t}{sep}{tag}"


def extract(b, key, t, name):
    folder = RUN / "adaptation" / name
    done = folder / "done.json"
    d = seal.read(done)
    assert d["steps"] == 128 and d["feedback"] == 32768
    if "revision" in d:
        folder = RUN/"binary-sft-v2"/name
        assert d==seal.read(folder/"done.json")
    records = [(f, seal.read(f)) for f in folder.glob("launch*.json")]
    assert records and all(int(x["gpu"]) == b//4 + 3 for f,x in records)
    launch, report = max(records,key=lambda pair: pair[1].get("started", pair[1].get("time")))
    a = report.get("time", report.get("started"))
    assert a > 0 and a < d["end"] and d["seconds"] <= d["end"]-a+1.
    # A resumed optimizer may have multiple active intervals, so a single
    # start-to-finish estimate would not be safe.
    assert not d.get("restored") and not d.get("resumed")
    return dict(id=name,size=b,learner=key,trial=t,gpu=int(report["gpu"]),start=a,
                seconds=d["seconds"],end=d["end"],meta=identity(done),launch=identity(launch))


def report(final):
    jobs = list(names())
    assert len(jobs) == len({j[3] for j in jobs}) == 42
    rows = [extract(*j) for j in jobs if (RUN/"adaptation"/j[3]/"done.json").exists()]
    if final:
        assert all(seal.finished(b) for b in SIZES) and len(rows)==42
    total = inventory(rows)
    print("Formal completed", len(rows), "of", len(jobs),
          "trainer, process sum, union, overlap hours", *(round(total[k]/3600,3)
          for k in ("trained","summed","union","overlap")), flush=True)
    cells = defaultdict(list)
    for row in rows:
        cells[(row["size"],row["learner"])].append(row)
    out = dict(total=total,cells={f"{b}-{m}":inventory(x) for (b,m),x in cells.items()},rows=rows)
    if final:
        seal.commit(FILES/"finished-training.json",out)
    folder=RUN.parent/"rev27"
    log=sampled(folder/"telemetry.csv",(4,5))
    now=datetime.now(timezone.utc)
    path=FILES/("window-"+now.strftime("%Y%m%dT%H%M%S.%fZ")+".json")
    seal.commit(path,dict(utc=now.isoformat(),instrument=identity(__file__),sampled=log,**out))
    print(path)
    for b,v in total["per_card"].items():
        if v["n"]:
            print(b,v["n"],round(v["union"]/3600,3),round(v["overlap"]/3600,3),v["maximum"])
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--final",action="store_true")
    args=cli.parse_args()
    checks()
    report(args.final)
