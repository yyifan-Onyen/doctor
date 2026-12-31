"""The automatic measures of the test plans (Appendix H of the paper), from the scores and readings of the two judges.

PYTHONPATH=. python docs/paper/scripts/make_results.py                      the test runs: writes tables/automatic.tex and tables/automatic_oss20b.tex
PYTHONPATH=. python docs/paper/scripts/make_results.py --split dev2 --out DIR    trial on development patients, never for the paper: refuses to write into it

A cell is the mean over the patients and, small, the standard deviation over the three evaluation seeds. A method without plans leaves its row empty. The main table, necessary changes counted by blind readers, does not come from here.
"""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import stdev

from plan.effects import OUT as EFFECTS
from plan.report import by_patient, load, mean, paired
from plan.score import OUT as SCORES

PAPER = Path(__file__).parents[1]
SIZES = {"qwen4b": "Qwen3-4B", "qwen8b": "Qwen3-8B"}
METHODS = {"untrained": r"\textsc{Untrained}", "manual": r"\textsc{Untrained + Manual}", "sft": r"\textsc{SFT}", "rubric": r"\textsc{\RR{}}", "break-or-feed": r"\textsc{\BoF{}} (ours)"}
COLUMNS = {"Checklist": r"Check. $\uparrow$", "Wrong": r"Wrong $\downarrow$", "Unrewarded": r"Unrew. $\uparrow$", "Break": r"Break $\uparrow$", "Feed": r"Feed $\downarrow$"}
JUDGES = {"mistral": "Mistral-Small-3.2-24B, which takes no part in training", "oss20b": "gpt-oss-20b, the judge during training"}


def stem(model: str, method: str, split: str) -> str:
    """Trained runs are named METHOD-SIZE, for example rubric-4b."""
    return f"plans-{model}-{method if method in ('untrained', 'manual') else f'{method}-{model[4:]}'}-{split}"


def rows(model: str, method: str, split: str, judge: str) -> dict[str, list[dict]]:
    name = stem(model, method, split)
    return {"points": load(SCORES, name, judge), "links": load(EFFECTS, name, judge)}


def patients(found: dict[str, list[dict]], seed: int | None = None) -> dict[str, dict[str, float]]:
    """All measures of each patient, over all seeds or for one."""
    out = defaultdict(dict)
    for part in found.values():
        for who, m in by_patient([r for r in part if seed is None or r["seed"] == seed]).items():
            out[who] |= m
    return out


def cell(found: dict, name: str) -> str:
    seeds = sorted({r["seed"] for part in found.values() for r in part})
    scale, digits = (100, 0) if name in ("Break", "Feed") else (1, 1 if name == "Checklist" else 2)
    average = lambda per: scale * mean(m[name] for m in per.values() if name in m)
    if not any(name in m for m in patients(found).values()):
        return r"\pend"
    spread = rf"{{\tiny$\pm${stdev(average(patients(found, s)) for s in seeds):.{digits}f}}}" if len(seeds) > 1 else ""
    return f"{average(patients(found)):.{digits}f}{spread}"


def table(split: str, judge: str) -> str:
    head = " & ".join(rf"\multicolumn{{5}}{{c}}{{\textbf{{{x}}}}}" for x in SIZES.values())
    body = "\n".join(f"{shown} & " + " & ".join(cell(rows(m, method, split, judge), c) for m in SIZES for c in COLUMNS) + r" \\" for method, shown in METHODS.items())
    return (
        "\\begin{table*}[t]\n\\centering\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{@{}lcccccccccc@{}}\n\\toprule\n"
        f"& {head} \\\\\n\\cmidrule(lr){{2-6}}\\cmidrule(l){{7-11}}\n\\textbf{{Method}} & " + " & ".join([*COLUMNS.values()] * 2) + f" \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
        f"\\caption{{Results on the test set, scored by {JUDGES[judge]}. Checklist out of 20, wrong advice out of 4, unrewarded points out of 9, links in percent. Small numbers are standard deviations over three evaluation seeds of the same weights.}}\n"
        f"\\label{{tab:{'automatic' if judge == 'mistral' else 'automatic-oss'}}}\n\\end{{table*}}\n"
    )


def criteria(split: str):
    """The lines of the first version of GOAL.md, kept only to check its hypothesis; the claim of the paper is judged by the lines in docs/design/plan/experiments.md."""
    for model in SIZES:
        for judge in JUDGES:
            per = {m: patients(rows(model, m, split, judge)) for m in METHODS}
            for name, other, good in [("Wrong", "rubric", "lower"), ("Wrong", "manual", "lower"), ("Checklist", "rubric", "not lower"), ("Checklist", "manual", "not lower"), ("Unrewarded", "untrained", "not lower")]:
                if per["break-or-feed"] and per[other]:
                    d, lo, hi = paired(per["break-or-feed"], per[other], name)
                    print(f"{model} {judge:8} {name:10} ours - {other:9} {d:+.2f} [{lo:+.2f}, {hi:+.2f}]  {good}: {'yes' if (hi < 0 if good == 'lower' else d >= 0) else 'NO'}")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", default="test")
    a.add_argument("--out", type=Path)
    a = a.parse_args()
    if a.split != "test" and (a.out is None or PAPER in [a.out.resolve(), *a.out.resolve().parents]):
        raise SystemExit("a trial needs --out outside the paper")
    out = a.out or PAPER / "tables"
    out.mkdir(parents=True, exist_ok=True)
    for judge, file in (("mistral", "automatic.tex"), ("oss20b", "automatic_oss20b.tex")):
        (out / file).write_text(table(a.split, judge))
    criteria(a.split)
