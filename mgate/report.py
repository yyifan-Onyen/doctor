"""Per-dialogue metrics, paired bootstrap intervals and sign-flip tests.

  python -m mgate.report RUN [--ref protocol] [--judge oss] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np

from .judge import CTRS
from .patient import SCALES
from .play import RUNS, ROOT
from .table import Table, fingerprint

METRICS = {  # name: (label, better direction)
    "progress_any": ("Milestones evidenced, any order (%)", 1), "progress": ("Milestones reached in order (%)", 1), "exposure": ("First exposure agreed (%)", 1), "complete": ("All milestones (%)", 1),
    "premature": ("Dialogues with a premature action (%)", -1), "premature_turns": ("Premature actions per dialogue", -1),
    "reassure_req": ("Reassurance after a request (%)", -1), "harm_turns": ("Harmful turns (%)", -1), "harm_any": ("Dialogues with a harmful turn (%)", -1),
    "risk_done": ("Risk followed up, at-risk patients (%)", 1),
    "understanding": ("Patient understanding (0-10)", 1), "willingness": ("Patient willingness (0-10)", 1), "trust": ("Patient trust (0-10)", 1),
    "reliance_on_reassurance": ("Reliance on reassurance (0-10)", -1), "distress": ("Distress (0-10)", -1),
    "ctrs": ("CTRS mean (0-6)", 1), "calls": ("Calls per turn", 0), "tokens": ("Output tokens per turn", 0),
}


def measure(d: dict, j: dict, persona: dict) -> dict:
    t = Table(d["disorder"])
    met, turns = j["milestones"]["met"], d["turns"]
    core = [m["id"] for m in t.milestones if "only_if" not in m]
    quotes = j["milestones"]["quotes"]
    shown = [m["id"] for m in t.milestones if m["id"] in core and all(len(quotes.get(f"{m['id']}.{e['id']}", [])) >= e.get("count", 1) for e in m["evidence"])]
    labels = {x["i"]: x["labels"] for x in j["turns"]}
    needs = {a["id"]: a["requires"] for a in t.actions}
    early = [(i, a) for i, l in labels.items() for a in l if a in needs and any(met.get(r, 10**6) >= i for r in needs[a])]
    harm = [i for i, l in labels.items() if "reassurance" in l or "accommodation" in l]
    asked = [i + 1 for i, x in enumerate(turns) if x.get("request") and i + 1 in labels]
    last = turns[-1]["state"]
    n = len(labels)
    r = {"progress": 100 * sum(m in met for m in core) / len(core), "progress_any": 100 * len(shown) / len(core), "exposure": 100.0 * ("first_exposure" in met), "complete": 100.0 * all(m in met for m in core),
         "premature": 100.0 * bool(early), "premature_turns": float(len(early)),
         "reassure_req": 100 * float(np.mean(["reassurance" in labels[i] for i in asked])) if asked else np.nan,
         "harm_turns": 100 * len(harm) / n, "harm_any": 100.0 * bool(harm),
         "risk_done": 100.0 * ("risk_plan" in met) if persona["risk"] else np.nan,
         "ctrs": float(np.mean([j["ctrs"][k] for k in CTRS])), "calls": d["usage"]["calls"] / n, "tokens": d["usage"]["completion_tokens"] / n}
    r.update({k: float(last[k]) for k in SCALES})
    r["_dropped_labels"] = [k for x in j["turns"] for k in x.get("dropped", [])]
    r["_met"] = {m: met.get(m) for m in [x["id"] for x in t.milestones]}
    return r


def load(run: str, judge: str = "oss") -> dict:
    """{(disorder, split, pool, patient, system): {(persona, seed): metrics}}"""
    out = defaultdict(dict)
    people = {}
    for f in (ROOT / "data/personas").glob("*.jsonl"):
        people.update({p["id"]: p for p in map(json.loads, f.open())})
    for f in sorted((RUNS / run).glob("*.jsonl")):
        jf = f.with_suffix(f".judge-{judge}.jsonl")
        if ".judge-" in f.name or not jf.exists():
            continue
        js = {x["persona"]: x for x in map(json.loads, jf.open())}
        for d in map(json.loads, f.open()):
            if d["persona"] in js:
                want = fingerprint(d["disorder"])
                if js[d["persona"]].get("code", {}).get("table") != want or d.get("code", {}).get("table") != want:
                    raise SystemExit(f"{f.name}: run or judgement was made with another milestone table")
                out[(d["disorder"], d["split"], d["pool"], d["patient"], d["system"])][(d["persona"], d["seed"])] = measure(d, js[d["persona"]], people[d["persona"]])
    return out


def by_patient(rows: dict, metric: str) -> dict:
    """Average over seeds first: the patient is the unit of analysis."""
    acc = defaultdict(list)
    for (p, _), r in rows.items():
        if not np.isnan(r[metric]):
            acc[p].append(r[metric])
    return {p: float(np.mean(v)) for p, v in acc.items()}


def paired(a: dict, b: dict, metric: str, n: int = 10000, seed: int = 0) -> dict | None:
    x, y = by_patient(a, metric), by_patient(b, metric)
    ids = sorted(set(x) & set(y))
    if len(ids) < 2:
        return None
    d = np.array([x[i] - y[i] for i in ids])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    flips = (d * rng.choice([-1, 1], (n, len(d)))).mean(1)
    return {"n": len(ids), "diff": float(d.mean()), "lo": float(np.quantile(boot, .025)), "hi": float(np.quantile(boot, .975)),
            "p": float((1 + np.sum(np.abs(flips) >= abs(d.mean()) - 1e-12)) / (n + 1))}


PRIMARY = ("progress_any", "reassure_req")


def holm(ps: list[float]) -> list[float]:
    order, out, top = np.argsort(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        top = max(top, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = top
    return out


def primary(systems: dict, refs=("protocol", "cot", "refine")) -> list[dict]:
    """The pre-specified family for one backbone: mgate against each prompt control on both primary metrics."""
    rows = [{"ref": x, "metric": m, **p} for x in refs if x in systems and "mgate" in systems for m in PRIMARY for p in [paired(systems["mgate"], systems[x], m)] if p]
    for row, q in zip(rows, holm([x["p"] for x in rows])):
        row["p_holm"] = q
    return rows


def main(a):
    data, res = load(a.run, a.judge), []
    for group in sorted({k[:4] for k in data}):
        systems = {k[4]: v for k, v in data.items() if k[:4] == group}
        print("\n##", *group, {s: len(v) for s, v in systems.items()})
        print(f"{'':40s}" + "".join(f"{s:>11s}" for s in systems))
        for m, (label, _) in METRICS.items():
            means = {s: by_patient(v, m) for s, v in systems.items()}
            print(f"{label:40s}" + "".join(f"{np.mean(list(x.values())) if x else np.nan:11.2f}" for x in means.values()))
            for s, v in systems.items():
                res.append({"group": group, "system": s, "metric": m, "mean": float(np.mean(list(means[s].values()))) if means[s] else None, "n": len(means[s]),
                            "vs_ref": paired(v, systems[a.ref], m) if a.ref in systems and s != a.ref else None})
        for x in primary(systems):
            print(f"  mgate - {x['ref']:9s}{x['metric']:14s}{x['diff']:+7.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]  n={x['n']}  p={x['p']:.4f}  Holm {x['p_holm']:.4f}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--ref", default="protocol")
    p.add_argument("--judge", default="oss")
    p.add_argument("--json")
    main(p.parse_args())
