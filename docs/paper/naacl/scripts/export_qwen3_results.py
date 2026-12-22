"""Tables and CSVs for the paired evidence-use study (GOAL 4), written in the paper's table format.

Standard library only. Reads the frozen per-case evaluation records on the doctor RAID (read-only) and writes

    tables/main_results.tex             main table (backbone blocks, methods as rows)
    tables/method_ablations.tex         collection, selection and supervision ablations
    tables/inference_references.tex     inference-only references
    tables/decision_breakdown.tex       appendix: intervals, decomposition, English replies, rewording
    tables/free_interview_transfer.tex  appendix: transfer to the earlier free-form interviews
    results/<study>/means.csv, contrasts.csv, by_seed.csv, dev_curve.csv, costs.csv, legacy.csv

Tables follow the paper format (tables/training_parameters.tex is static and not touched): one table
per file, booktabs, \\footnotesize, caption above the tabular. Activities are weighted equally; trained
methods are first averaged over the three seeds within each activity; intervals resample the 24 test
activities (5,000 draws); differences are paired within activity. Trained rows show the three-seed mean
as $x_{\\pm s}$, where s is the sample standard deviation (n-1) of the three per-seed activity-weighted
means. In the main and ablation tables \\hlfirst and \\hlsecond mark the best and second-best value of
each column and backbone at displayed precision (ties share a mark).

Studies. Run names are templates ({tag} is 1p7b or 4b, {variant} is random, nofilter or plain):

    --study qwen3  (default, the current manuscript) grounded-qwen3-{tag}, grpo-qwen3-{tag},
                   grounded-qwen3-{tag}-{variant}, legacy-qwen3-{tag}; 8 rounds of 5 updates;
                   the test rows of intermediate checkpoints are R1, R2, R4 and R6.
    --study r4     (re-run with new parameters) grounded-r4-{tag}, grpo-r4-{tag},
                   grounded-r4-{tag}-{variant}, legacy-r4-{tag}; 4 rounds of 10 updates; the protocol
                   tests only the final round of every method, so no intermediate test rows.

Inside a run the records are named s<seed>-on-r<R> (DoctorRSI), s<seed>-static-r<R> (fixed collector),
s<seed>-once (one-shot SFT), s<seed>-decision-r<R> (decision supervision) and s<seed>-on-r<R>-card; the
GRPO run holds test/s<seed>-grpo and dev/s<seed>-grpo-r<k> (adapters at
checkpoints/<grpo run>/grpo-s<seed>/step-<10k>), and its reworded-test records live in the main run.
Every template and count can be overridden on the command line, for example

    python3 docs/paper/naacl/scripts/export_qwen3_results.py                    # qwen3: current tables
    python3 docs/paper/naacl/scripts/export_qwen3_results.py --study r4         # the r4 runs
    python3 docs/paper/naacl/scripts/export_qwen3_results.py --study r4 --checkpoint-rounds 1 2 3
    python3 docs/paper/naacl/scripts/export_qwen3_results.py --grpo-run 'grpo-trl-qwen3-{tag}'

To switch the default permanently, change DEFAULT_STUDY below. Records that do not exist yet leave "--"
in the tables, so the script can run while a study is in progress. Afterwards redraw the development
curve with build_qwen3_figures.py --study <same study>.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean, stdev

ROOT = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs")
PAPER = Path(__file__).resolve().parents[1]
TABLES = PAPER / "tables"
SEEDS = (6221, 1731, 9083)
SIZES = {"1.7B": "1p7b", "4B": "4b"}
STUDIES = {
    "qwen3": dict(main="grounded-qwen3-{tag}", grpo="grpo-qwen3-{tag}", variant="grounded-qwen3-{tag}-{variant}",
                  legacy="legacy-qwen3-{tag}", rounds=8, updates=5, checkpoint_rounds=(1, 2, 4, 6),
                  capped_grpo_1p7b=True),
    "r4": dict(main="grounded-r4-{tag}", grpo="grpo-r4-{tag}", variant="grounded-r4-{tag}-{variant}",
               legacy="legacy-r4-{tag}", rounds=4, updates=10, checkpoint_rounds=(),
               capped_grpo_1p7b=False),  # the 1.7B GRPO budget is not fixed yet; edit the caption if it is capped
    # r5: the r4 recipe with the frozen reader switched from gpt-oss-20b to Qwen3-14B (thinking disabled).
    "r5": dict(main="grounded-r5-{tag}", grpo="grpo-r5-{tag}", variant="grounded-r5-{tag}-{variant}",
               legacy="legacy-r5-{tag}", rounds=4, updates=10, checkpoint_rounds=(),
               capped_grpo_1p7b=False),
}
DEFAULT_STUDY = "qwen3"
VARIANTS = (("random", "w/o selection"), ("nofilter", "w/o full-score filter"), ("plain", "w/o collection prompt"))

# Set by configure().
STUDY = None
ROUNDS = UPDATES = None
DEST = None


def configure(args):
    global STUDY, ROUNDS, UPDATES, DEST
    STUDY = dict(STUDIES[args.study], name=args.study)
    for key in ("main", "grpo", "variant", "legacy"):
        if getattr(args, key + "_run"):
            STUDY[key] = getattr(args, key + "_run")
    if args.rounds:
        STUDY["rounds"] = args.rounds
    if args.updates_per_round:
        STUDY["updates"] = args.updates_per_round
    if args.checkpoint_rounds is not None:
        STUDY["checkpoint_rounds"] = tuple(args.checkpoint_rounds)
    ROUNDS, UPDATES = STUDY["rounds"], STUDY["updates"]
    DEST = PAPER / "results" / args.study


def main_run(size):
    return ROOT / STUDY["main"].format(tag=SIZES[size])


def grpo_run(size):
    return ROOT / STUDY["grpo"].format(tag=SIZES[size])


def seeded(run, pattern):
    return [(run, pattern.format(s=s)) for s in SEEDS]


def sources(size, split="test"):
    """Method label -> list of (run directory, record name). One entry per seed for trained methods."""
    run, tag = main_run(size), SIZES[size]
    out = {
        "Vanilla": [(run, "raw")],
        "ReAct": [(run, "react")],
        "SFT": seeded(run, "s{s}-once"),
        "GRPO": seeded(run if split == "stress" else grpo_run(size),
                       "s{s}-grpo" if split != "dev" else "s{s}-grpo-r%d" % ROUNDS),
        "DoctorRSI": seeded(run, "s{s}-on-r%d" % ROUNDS),
        "Fixed collector": seeded(run, "s{s}-static-r%d" % ROUNDS),
        "Decision supervision": seeded(run, "s{s}-decision-r%d" % ROUNDS),
        "Vanilla + interview prompt": [(run, "prompt")],
        "DoctorRSI + interview prompt": seeded(run, "s{s}-on-r%d-card" % ROUNDS),
        "Oracle questions": [(run, "oracle")],
        "Always first option": [(run, "position")],
        "gpt-oss-20b doctor": [(run, "20b")],
    }
    for r in range(1, ROUNDS + 1):
        out[f"DoctorRSI R{r}"] = seeded(run, "s{s}-on-r%d" % r)
    for variant, label in VARIANTS:
        out[label] = seeded(ROOT / STUDY["variant"].format(tag=tag, variant=variant), "s{s}-on-r%d" % ROUNDS)
    return out


def score(c, questions, prediction):
    hits = [2 * c["target"] + k in questions and prediction[k] == c["truth"][k] for k in range(2)]
    return 4 * sum(hits) + 2 * all(hits)


def load_cases(run, split):
    return json.loads((ROOT.parent / "data" / run.name / f"{split}.json").read_text())


def per_activity(cases, rows):
    """Activity -> metric -> value for one evaluated model."""
    truth = {c["id"]: c for c in cases}
    by_id = {r["id"]: r for r in rows}
    if set(by_id) != set(truth):
        raise ValueError("Evaluation assignment differs from the frozen split")
    pairs = defaultdict(list)
    for c in cases:
        pairs[c["pair"]].append(c)
    fam = defaultdict(lambda: defaultdict(list))
    for pair in pairs.values():
        decisions, replies = [], []
        for c, other in (pair, pair[::-1]):
            e, o = by_id[c["id"]], by_id[other["id"]]
            if score(c, e["questions"], e["decision"]) != e["decision_score"]:
                raise ValueError("Stored decision score disagrees with the case key")
            asked = [2 * c["target"] + k in e["questions"] for k in (0, 1)]
            prose = score(c, e["questions"], e["meaning"]) if e["valid"] else 0
            swapped = score(c, e["questions"], o["meaning"]) if o["valid"] else 0
            s = fam[c["family"]]
            s["decision"].append(e["decision_score"])
            s["asked_both"].append(100 * all(asked))
            s["asked_any"].append(50 * sum(asked))
            if all(asked):
                s["correct_given_asked"].append(100 * (list(e["decision"]) == c["truth"]))
            s["prose"].append(prose)
            s["prose_swap_gap"].append(prose - swapped)
            s["reply_valid"].append(100 * bool(e["valid"]))
            decisions.append(e["decision_score"])
            replies.append(prose)
        fam[pair[0]["family"]]["twins"].append(100 * all(v == 10 for v in decisions))
        fam[pair[0]["family"]]["prose_twins"].append(100 * all(v == 10 for v in replies))
    return {f: {k: mean(v) for k, v in m.items()} for f, m in fam.items()}


def collapse(tables):
    families = sorted(tables[0])
    if any(sorted(t) != families for t in tables):
        raise ValueError("Mismatched activities across seeds")
    keys = set.intersection(*[set(t[f]) for t in tables for f in families])
    return {f: {k: mean(t[f][k] for t in tables) for k in keys} for f in families}


_draws = {}


def interval(values):
    values = list(values)
    n = len(values)
    if n not in _draws:
        rng = random.Random(20261130 + n)
        _draws[n] = [rng.choices(range(n), k=n) for _ in range(5000)]
    draws = sorted(sum(values[i] for i in ix) / n for ix in _draws[n])
    return mean(values), draws[124], draws[4874]


def load_seeds(entries, split):
    """Per-seed activity tables, or None if any record is missing."""
    tables = []
    for run, name in entries:
        path = run / split / f"{name}.json"
        if not path.exists():
            return None
        tables.append(per_activity(load_cases(run, split), json.loads(path.read_text())))
    return tables


def load(entries, split):
    tables = load_seeds(entries, split)
    return None if tables is None else collapse(tables)


def write_csv(name, rows):
    DEST.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (DEST / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def fmt(x, digits=2):
    return "--" if x is None else f"{x:.{digits}f}"


# ---------------------------------------------------------------------------------------------- LaTeX helpers

def digits(metric):
    return 2 if metric in ("decision", "prose") else 1


def number(value, digits, sd=None, mark=None):
    """$x$ or $x_{\\pm s}$, optionally wrapped in \\hlfirst / \\hlsecond; "--" when missing."""
    if value is None:
        return "--"
    text = f"{value:.{digits}f}" + (f"_{{\\pm {sd:.{digits}f}}}" if sd is not None else "")
    return f"\\{mark}{{${text}$}}" if mark else f"${text}$"


def marks(values, digits):
    """Row -> 'hlfirst' / 'hlsecond' for the best and second-best displayed value (higher is better)."""
    shown = {k: float(f"{v:.{digits}f}") for k, v in values.items() if v is not None}
    levels = sorted(set(shown.values()), reverse=True)
    out = {}
    for k, v in shown.items():
        if v == levels[0]:
            out[k] = "hlfirst"
        elif len(levels) > 1 and v == levels[1]:
            out[k] = "hlsecond"
    return out


def write_table(name, label, caption, spec, header, body, star=False, place="t", sep="6pt"):
    env = "table*" if star else "table"
    lines = [f"% Generated by scripts/export_qwen3_results.py --study {STUDY['name']}; edit the script, not this file.",
             rf"\begin{{{env}}}[{place}]", rf"    \caption{{{caption}}}", rf"    \label{{{label}}}",
             r"    \renewcommand{\arraystretch}{1.0}", rf"    \centering \footnotesize \setlength{{\tabcolsep}}{{{sep}}}",
             rf"    \begin{{tabular}}{{{spec}}}", r"        \toprule"]
    lines += ["        " + h for h in header] + [r"        \midrule"] + ["        " + b for b in body]
    lines += [r"        \bottomrule", r"    \end{tabular}", rf"\end{{{env}}}"]
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def block(width, size):
    return rf"\multicolumn{{{width}}}{{l}}{{\textit{{Qwen3-{size}}}}} \\"


SEED_NOTE = "Values of trained methods are mean $\\pm$ standard deviation over three seeds."
MARK_NOTE = "The \\hlfirst{best} and \\hlsecond{second-best} results in each column and backbone are highlighted."


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--study", choices=sorted(STUDIES), default=DEFAULT_STUDY)
    for key in ("main", "grpo", "variant", "legacy"):
        parser.add_argument(f"--{key}-run", help=f"override the {key} run-name template")
    parser.add_argument("--rounds", type=int, help="override the number of rounds")
    parser.add_argument("--updates-per-round", type=int, help="override the updates per round")
    parser.add_argument("--checkpoint-rounds", type=int, nargs="*",
                        help="DoctorRSI rounds shown as intermediate test rows of the ablation table")
    configure(parser.parse_args())

    means, contrasts, by_seed, tables, spread = [], [], [], {}, {}
    for split in ("test", "dev", "stress"):
        for size in SIZES:
            for label, entries in sources(size, split).items():
                seeds = load_seeds(entries, split)
                if seeds is None:
                    continue
                t = collapse(seeds)
                tables[split, size, label] = t
                metrics = sorted(set.intersection(*[set(m) for m in t.values()]))
                for k in metrics:
                    m, lo, hi = interval(v[k] for v in t.values())
                    means.append(dict(split=split, size=size, method=label, metric=k, seeds=len(entries),
                                      activities=len(t), mean=round(m, 4), lo=round(lo, 4), hi=round(hi, 4)))
                    per_seed = [mean(s[f][k] for f in s) for s in seeds]
                    for (_, name), v in zip(entries, per_seed):
                        by_seed.append(dict(split=split, size=size, method=label, record=name, metric=k,
                                            mean=round(v, 4)))
                    spread[split, size, label, k] = stdev(per_seed) if len(per_seed) > 1 else None
            for a, b in (("DoctorRSI", "Vanilla"), ("DoctorRSI", "SFT"), ("DoctorRSI", "GRPO"),
                         ("DoctorRSI", "ReAct"), ("DoctorRSI", "Fixed collector"), ("SFT", "Fixed collector"),
                         ("DoctorRSI", "Vanilla + interview prompt"), ("DoctorRSI + interview prompt", "DoctorRSI"),
                         ("Decision supervision", "DoctorRSI"), ("w/o selection", "DoctorRSI"),
                         ("w/o full-score filter", "DoctorRSI"), ("w/o collection prompt", "DoctorRSI"),
                         ("DoctorRSI R1", "Vanilla"), ("DoctorRSI", "DoctorRSI R1")):
                if (split, size, a) not in tables or (split, size, b) not in tables:
                    continue
                ta, tb = tables[split, size, a], tables[split, size, b]
                for k in ("decision", "twins", "asked_both", "prose", "prose_twins"):
                    m, lo, hi = interval(ta[f][k] - tb[f][k] for f in ta)
                    contrasts.append(dict(split=split, size=size, a=a, b=b, metric=k, mean=round(m, 4),
                                          lo=round(lo, 4), hi=round(hi, 4)))
    write_csv("means.csv", means)
    write_csv("contrasts.csv", contrasts)
    write_csv("by_seed.csv", by_seed)
    index = {(r["split"], r["size"], r["method"], r["metric"]): r for r in means}

    def value(split, size, label, metric):
        r = index.get((split, size, label, metric))
        return None if r is None else r["mean"]

    def cell(split, size, label, metric, mark=None):
        return number(value(split, size, label, metric), digits(metric), spread.get((split, size, label, metric)), mark)

    total = ROUNDS * UPDATES
    capped = " GRPO on 1.7B scored fewer question paths than DoctorRSI (Section~\\ref{sec:experimental_setup})." \
        if STUDY["capped_grpo_1p7b"] else ""

    # Main table: backbone blocks, methods as rows.
    methods = (("Vanilla", "Vanilla"), ("ReAct", "ReAct"), ("SFT", "SFT"), ("GRPO", "GRPO"), ("DoctorRSI", "DoctorRSI (Ours)"))
    body = []
    for size in SIZES:
        if body:
            body.append(r"\midrule")
        body.append(block(3, size))
        hl = {m: marks({label: value("test", size, label, m) for label, _ in methods}, digits(m))
              for m in ("decision", "twins")}
        for label, text in methods:
            cells = [cell("test", size, label, m, hl[m].get(label)) for m in ("decision", "twins")]
            body.append(rf"\quad {text} & " + " & ".join(cells) + r" \\")
    write_table("main_results", "tab:main_results",
                "Paired evidence use on 432 held-out cases (216 pairs, 24 activities). Decision is the exact structured "
                "score (0--10); both twins is the percentage of pairs whose two cases both score 10. Trained rows average "
                f"three seeds; every trained method receives {total} updates.{capped} Intervals are in "
                f"Table~\\ref{{tab:decision_breakdown}}. {SEED_NOTE} {MARK_NOTE}",
                "lcc", [r"\textbf{Method} & \textbf{Decision} & \textbf{Both twins (\%)} \\"], body)

    # Ablations: absolute scores and paired differences from the final DoctorRSI round.
    def delta(size, a, b, metric):
        for r in contrasts:
            if (r["split"], r["size"], r["a"], r["b"], r["metric"]) == ("test", size, a, b, metric):
                return r
        return None

    def signed(r, digits=2):
        if r is None:
            return "--"
        return f"${r['mean']:+.{digits}f}\\ [{r['lo']:+.{digits}f}, {r['hi']:+.{digits}f}]$"

    groups = [(None, [(f"DoctorRSI (Ours, R{ROUNDS})", "DoctorRSI", None)]),
              ("(a) Collection", [("Fixed collector", "Fixed collector", ("DoctorRSI", "Fixed collector"))]
               + [(f"DoctorRSI R{r}", f"DoctorRSI R{r}", None) for r in STUDY["checkpoint_rounds"]]
               + [("One-shot SFT", "SFT", ("DoctorRSI", "SFT"))]),
              ("(b) Selection and supervision",
               [(label, label, (label, "DoctorRSI")) for _, label in VARIANTS]
               + [("Decision supervision", "Decision supervision", ("Decision supervision", "DoctorRSI"))])]
    rows = [r for _, g in groups for r in g]
    columns = (("1.7B", "decision"), ("4B", "decision"), ("4B", "twins"))
    hl = {c: marks({label: value("test", c[0], label, c[1]) for _, label, _ in rows}, digits(c[1])) for c in columns}
    body = []
    for title, members in groups:
        if title:
            body += [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{title}}}}} \\"]
        for text, label, pair in members:
            ds = {}
            for size in SIZES:
                d = delta(size, *pair, "decision") if pair else None
                if d is not None and pair[0] == "DoctorRSI":
                    d = dict(d, mean=-d["mean"], lo=-d["hi"], hi=-d["lo"])
                ds[size] = d
            c = {k: cell("test", k[0], label, k[1], hl[k].get(label)) for k in columns}
            prefix = r"\quad " if title else ""
            body.append(f"{prefix}{text} & {c['1.7B', 'decision']} & {signed(ds['1.7B'])} & {c['4B', 'decision']} & "
                        f"{c['4B', 'twins']} & {signed(ds['4B'])} \\\\")
    checkpoints = (f" R$k$ rows are intermediate checkpoints of the same DoctorRSI runs ({UPDATES}$k$ updates)."
                   if STUDY["checkpoint_rounds"] else "")
    write_table("method_ablations", "tab:method_ablations",
                "Ablations (test, three seeds). $\\Delta$ is the paired difference variant minus final DoctorRSI with a "
                f"95\\% activity-bootstrap interval; negative values favor DoctorRSI.{checkpoints} Collection ablations (a) "
                "were run at both sizes; selection and supervision ablations (b) on Qwen3-4B only. "
                f"{SEED_NOTE} The \\hlfirst{{best}} and \\hlsecond{{second-best}} results in each column are highlighted.",
                "lcc|ccc",
                [r"\multirow{2}{*}{\textbf{Method}} & \multicolumn{2}{c|}{\textbf{Qwen3-1.7B}} & "
                 r"\multicolumn{3}{c}{\textbf{Qwen3-4B}} \\",
                 r"& Decision & $\Delta$ & Decision & Both twins (\%) & $\Delta$ \\"], body, star=True, sep="4pt")

    # Inference-only references, both sizes.
    body = []
    for size in SIZES:
        if body:
            body.append(r"\midrule")
        body.append(block(3, size))
        for label in ("Vanilla", "Vanilla + interview prompt", "DoctorRSI", "DoctorRSI + interview prompt",
                      "Oracle questions", "Always first option", "gpt-oss-20b doctor"):
            text = r"\qquad + interview prompt" if label.endswith(" + interview prompt") else rf"\quad {label}"
            body.append(f"{text} & " + " & ".join(cell("test", size, label, m) for m in ("decision", "twins")) + r" \\")
    write_table("inference_references", "tab:inference_references",
                "Inference-only references on the test set. Oracle questions supplies both target questions, so only the "
                "interpretation is the model's. The 20B doctor is the same model in both backbone blocks. " + SEED_NOTE,
                "lcc", [r"\textbf{Reference} & \textbf{Decision} & \textbf{Both twins (\%)} \\"], body, sep="4pt")

    # Appendix: intervals, decomposition, English replies and rewording.
    body = []
    for size in SIZES:
        if body:
            body.append(r"\midrule")
        body.append(block(7, size))
        for label in ("Vanilla", "ReAct", "SFT", "GRPO", "DoctorRSI", "Fixed collector"):
            r = index.get(("test", size, label, "decision"))
            ci = "--" if r is None else f"$[{fmt(r['lo'], 1)}, {fmt(r['hi'], 1)}]$"
            body.append(rf"\quad {label} & {cell('test', size, label, 'decision')} & {ci} & "
                        f"{cell('test', size, label, 'asked_both')} & {cell('test', size, label, 'correct_given_asked')} & "
                        f"{cell('test', size, label, 'prose')} & {cell('stress', size, label, 'decision')} \\\\")
    write_table("decision_breakdown", "tab:decision_breakdown",
                "Test decision score with 95\\% activity-bootstrap interval, the percentage of cases in which both target "
                "questions were asked, the percentage of those cases with the fully correct interpretation, the exploratory "
                "English-reply score (0--10, reader failed calibration), and the decision score on the reworded test. "
                + SEED_NOTE,
                "lcccccc",
                [r"\textbf{Method} & \textbf{Decision} & \textbf{95\% CI} & \textbf{Asked both (\%)} & "
                 r"\textbf{Correct $\mid$ asked (\%)} & \textbf{English reply} & \textbf{Reworded decision} \\"],
                body, star=True, place="ht", sep="4pt")

    # Development curves (after every round).
    curve = []
    for size in SIZES:
        run = main_run(size)
        series = {"DoctorRSI": lambda s, r: (run, f"s{s}-on-r{r}"),
                  "Fixed collector": lambda s, r: (run, f"s{s}-on-r1" if r == 1 else f"s{s}-static-r{r}"),
                  "GRPO": lambda s, r: (grpo_run(size), f"s{s}-grpo-r{r}")}
        base = load([(run, "raw")], "dev")
        if base:
            curve.append(dict(size=size, method="Vanilla", seed="mean", steps=0,
                              decision=mean(v["decision"] for v in base.values()),
                              twins=mean(v["twins"] for v in base.values())))
        for label, where in series.items():
            for r in range(1, ROUNDS + 1):
                for s in SEEDS:
                    t = load([where(s, r)], "dev")
                    if t:
                        curve.append(dict(size=size, method=label, seed=s, steps=UPDATES * r,
                                          decision=mean(v["decision"] for v in t.values()),
                                          twins=mean(v["twins"] for v in t.values())))
        for s in SEEDS:
            t = load([(run, f"s{s}-once")], "dev")
            if t:
                curve.append(dict(size=size, method="SFT", seed=s, steps=UPDATES * ROUNDS,
                                  decision=mean(v["decision"] for v in t.values()), twins=mean(v["twins"] for v in t.values())))
    write_csv("dev_curve.csv", curve)
    write_csv("costs.csv", costs())
    legacy = legacy_rows()
    write_csv("legacy.csv", legacy)
    index_l = {(r["size"], r["split"], r["method"]): r for r in legacy}
    body = []
    for size in SIZES:
        if body:
            body.append(r"\midrule")
        body.append(block(5, size))
        for label in ("Vanilla", "SFT", "GRPO", "DoctorRSI"):
            o, c = index_l.get((size, "original", label)), index_l.get((size, "confirmation", label))
            cells = [number(o and o[k], 2) for k in ("total", "elicitation", "response")] + [number(c and c["total"], 2)]
            body.append(rf"\quad {label} & " + " & ".join(cells) + r" \\")
    write_table("free_interview_transfer", "tab:free_interview_transfer",
                "Transfer to the earlier free-form interviews (Appendix~\\ref{app:free_interview_study}; 48 original and 24 "
                "confirmation interviews, 20B router and judge). Eliciting is the two disclosure flags (0--4); the final "
                "reply is the three judged ratings (0--6). Trained rows pool three seeds.",
                "lcccc",
                [r"\textbf{Method} & \textbf{Total} & \textbf{Eliciting (0--4)} & \textbf{Final reply (0--6)} & "
                 r"\textbf{Confirmation total} \\"], body, star=True, place="ht")
    print("wrote", DEST, "and", TABLES)


def legacy_rows():
    """Free-interview transfer (20B router and judge): activity-weighted means over scored interviews."""
    out = []
    for size, tag in SIZES.items():
        base = ROOT / STUDY["legacy"].format(tag=tag) / "legacy"
        for split in ("original", "confirmation"):
            groups = {"Vanilla": ["raw"], "DoctorRSI": [f"s{s}-on-r{ROUNDS}" for s in SEEDS],
                      "SFT": [f"s{s}-once" for s in SEEDS], "GRPO": [f"s{s}-grpo" for s in SEEDS]}
            for label, names in groups.items():
                files = [base / split / f"{n}.json" for n in names]
                if not all(f.exists() for f in files):
                    continue
                fam = defaultdict(lambda: defaultdict(list))
                assigned = scored = 0
                for f in files:
                    for e in json.loads(f.read_text()):
                        assigned += 1
                        if e.get("score") is None:
                            continue
                        scored += 1
                        d = e["dimensions"]
                        fam[e["family"]]["total"].append(e["score"])
                        fam[e["family"]]["elicitation"].append(sum(d[:2]))
                        fam[e["family"]]["response"].append(sum(d[2:]))
                row = dict(size=size, split=split, method=label, assigned=assigned, scored=scored)
                for k in ("total", "elicitation", "response"):
                    row[k] = round(mean(mean(v[k]) for v in fam.values()), 4)
                out.append(row)
    return out


def grpo_learner(folder):
    """Updates and training seconds of one GRPO seed, for the archived custom learner and for TRL."""
    done = [json.loads(p.read_text()) for p in sorted(folder.glob("done-*.json"))]
    if done and "global_step" in done[-1]:  # TRL GRPOTrainer: one file with the trainer state
        runtime = [h["train_runtime"] for h in done[-1].get("log_history", []) if "train_runtime" in h]
        return done[-1]["global_step"], round(runtime[-1]) if runtime else None
    return len(done), round(sum(d["seconds"] for d in done))


def costs():
    """Per seed and method: scored question paths, reader calls for selection, supervised tokens, updates, seconds."""
    out = []
    for size in SIZES:
        run, tag = main_run(size), SIZES[size]
        ckpt = ROOT.parent / "checkpoints" / run.name
        for s in SEEDS:
            for arm, pools in (("DoctorRSI", [f"s{s}-r0-shared"] + [f"s{s}-r{r}-on" for r in range(1, ROUNDS)]),
                               ("Fixed collector", [f"s{s}-r0-shared"] + [f"s{s}-r{r}-static" for r in range(1, ROUNDS)])):
                summaries = [run / "collection" / p / "summary.json" for p in pools]
                if not all(p.exists() for p in summaries):
                    continue
                info = [json.loads(p.read_text()) for p in summaries]
                names = [f"s{s}-on-r1"] + [f"s{s}-{'on' if arm == 'DoctorRSI' else 'static'}-r{r + 1}" for r in range(1, ROUNDS)]
                recs = [ckpt / f"{n}.json" for n in names]
                if not all(p.exists() for p in recs):
                    continue
                recs = [json.loads(p.read_text()) for p in recs]
                seconds = sum(json.loads((Path(r["adapter"]) / "all_results.json").read_text())["train_runtime"] for r in recs)
                out.append(dict(size=size, method=arm, seed=s, configurations=sum(i["cases"] for i in info),
                                question_paths=sum(i["question_paths"] for i in info),
                                selection_reader_calls=sum(4 * i["fully_correct"] for i in info),
                                supervised_tokens=sum(r["audit"]["tokens"] for r in recs),
                                updates=sum(r["steps"] for r in recs), train_seconds=round(seconds)))
            rec = ckpt / f"s{s}-once.json"
            if rec.exists():
                r = json.loads(rec.read_text())
                out.append(dict(size=size, method="SFT", seed=s, supervised_tokens=r["audit"]["tokens"], updates=r["steps"],
                                train_seconds=round(json.loads((Path(r["adapter"]) / "all_results.json").read_text())["train_runtime"])))
            folder = ROOT.parent / "checkpoints" / grpo_run(size).name / f"grpo-s{s}"
            if (folder / "rollouts.jsonl").exists():
                roll = [json.loads(x) for x in (folder / "rollouts.jsonl").read_text().splitlines()]
                updates, seconds = grpo_learner(folder)
                out.append(dict(size=size, method="GRPO", seed=s, configurations=sum(x["cases"] for x in roll),
                                question_paths=sum(x["paths"] for x in roll), selection_reader_calls=2 * sum(x["paths"] for x in roll),
                                updates=updates, train_seconds=seconds,
                                rollout_seconds=round(sum(x["seconds"] for x in roll))))
    return out


if __name__ == "__main__":
    main()
