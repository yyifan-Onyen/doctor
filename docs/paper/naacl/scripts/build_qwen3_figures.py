"""Development curves of the paired evidence-use study (Figure fig:development_curve).

Reads results/<study>/dev_curve.csv, written by export_qwen3_results.py --study <study>, and writes
figures/development_score_versus_update.pdf. The x axis is optimizer updates: each round adds the number of
updates per round recorded in the CSV (qwen3: 8 rounds of 5 updates; r4: 4 rounds of 10 updates), and
one-shot SFT is drawn at the final update count. Needs matplotlib, which the runtime env lacks:

    /raid/home/CAMCA/yz646/conda-envs/doctor/bin/python docs/paper/naacl/scripts/build_qwen3_figures.py               # qwen3
    /raid/home/CAMCA/yz646/conda-envs/doctor/bin/python docs/paper/naacl/scripts/build_qwen3_figures.py --study r4    # r4
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = "qwen3"
COLORS = {"DoctorRSI": "#1f5fa8", "Fixed collector": "#c9772b", "GRPO": "#4d9a5a", "SFT": "#8a3b8f", "Vanilla": "#666666"}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--study", default=DEFAULT_STUDY, help="results/<study>/dev_curve.csv to draw (qwen3 or r4)")
args = parser.parse_args()
source = HERE / "results" / args.study / "dev_curve.csv"
if not source.exists():
    raise SystemExit(f"{source} is missing: run export_qwen3_results.py --study {args.study} first")
rows = list(csv.DictReader(source.open()))
total = max(int(r["steps"]) for r in rows)
fig, axes = plt.subplots(1, 4, figsize=(12.5, 2.7), constrained_layout=True)
for col, (size, metric, label) in enumerate([(s, m, l) for s in ("1.7B", "4B")
                                             for m, l in (("decision", "Decision score"), ("twins", "Both twins (%)"))]):
    ax = axes[col]
    data = [r for r in rows if r["size"] == size]
    base = [float(r[metric]) for r in data if r["method"] == "Vanilla"]
    if base:
        ax.axhline(base[0], color=COLORS["Vanilla"], lw=1, ls=":", label="Vanilla")
    for method in ("DoctorRSI", "Fixed collector", "GRPO"):
        series = defaultdict(dict)
        for r in data:
            if r["method"] == method:
                series[r["seed"]][int(r["steps"])] = float(r[metric])
        if not series:
            continue
        for s, pts in series.items():
            xs = sorted(pts)
            ax.plot([0] + xs, [base[0] if base else None] + [pts[x] for x in xs], color=COLORS[method], lw=.6, alpha=.35)
        steps = sorted(set.intersection(*[set(p) for p in series.values()]))
        avg = [mean(p[x] for p in series.values()) for x in steps]
        ax.plot([0] + steps, ([base[0]] if base else [avg[0]]) + avg, color=COLORS[method], lw=1.8, marker="o", ms=2.5, label=method)
    sft = [(int(r["steps"]), float(r[metric])) for r in data if r["method"] == "SFT"]
    if sft:
        ax.scatter([x for x, _ in sft], [y for _, y in sft], color=COLORS["SFT"], s=10, alpha=.5)
        ax.scatter([sft[0][0]], [mean(y for _, y in sft)], color=COLORS["SFT"], marker="D", s=28, label="SFT (one-shot)")
    ax.set_title(f"Qwen3-{size}", fontsize=9)
    ax.set_xlabel("Updates", fontsize=8)
    ax.set_ylabel(label, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_xticks(range(0, total + 1, 10))
    ax.grid(alpha=.25, lw=.5)
seen = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(l, h)
labels, handles = list(seen), list(seen.values())
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(.5, -.12))
out = HERE / "figures" / "development_score_versus_update.pdf"
fig.savefig(out, bbox_inches="tight")
print("wrote", out)
