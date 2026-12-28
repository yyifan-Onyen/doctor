"""Development pilot. No fresh interviews, identifiers, or loaded test data."""
from argparse import ArgumentParser
from dataclasses import replace
import json

import numpy as np

from . import swap_fit as f, swap_state as inputs


def emit(size, part, label, value):
    d = f.assess(part, value)
    raw = f.assess(part, value, False)
    print(size, part, label, *(round(100*float(z), 3) for z in
          [d["joint"], raw["joint"], d["hit"], d["unsupported"], *d["by_kind"].values()]),
          flush=True)


def pilot(size, styles, pool, part):
    assert part in ("dev", "screen", "confirm")
    assert part not in f.POOLS[pool]
    print("SIZE SPLIT RECIPE joint noMath individual unsupported",
          "literal others correction imaginary duration clock circumstance manner")
    base = {}
    for s in styles:
        _, score, _, inv, doc = inputs.collect(size, part, s)
        print(s, doc["tokens"], doc["seconds"], flush=True)
        base[s] = f.margins(score)[inv]
        emit(size, part, s+"-first", score[:,0][inv])
        emit(size, part, s+"-second", -score[:,1][inv])
        emit(size, part, s+"-mean", base[s])
    emit(size, part, "union", sum(base.values()))
    for ss in [(s,) for s in styles] + ([tuple(styles)] if len(styles) > 1 else []):
        model = f.Recipe(styles=ss, pool=pool)
        variants = {"odd": {}, "individual": dict(tilt=0.),
                    "anchored": dict(anchor=.5), "last": dict(depths=f.LAST),
                    "middle": dict(depths=(1,2,3)), "one": dict(axis="first"),
                    "even": dict(axis="even"), "center": dict(axis="centered")}
        if pool == "full":
            variants = {k:variants[k] for k in ("odd", "anchored", "individual")}
        for name, args in variants.items():
            spec = replace(model, **args)
            fit = f.Reader.train(size, spec)
            emit(size, part, "_".join(ss)+"-"+name, fit.decision(part))
            print(json.dumps(fit.details, sort_keys=True), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("size", type=int, choices=(4,8))
    p.add_argument("styles", nargs="+", choices=inputs.STYLES)
    p.add_argument("--pool", choices=f.POOLS, default="small")
    p.add_argument("--part", choices=("dev","screen","confirm"), default="dev")
    args = p.parse_args()
    pilot(args.size, args.styles, args.pool, args.part)
