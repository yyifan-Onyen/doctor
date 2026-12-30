"""The appendix parts that repeat the code: wording of the links, prompts, checklist. Run by compile.sh; writes contents/gen_*.tex.

The example patient is Alex, card ocd-course-dev-001 of the development set.
"""

import re
from pathlib import Path

from plan.cases import patients
from plan.checklist import SECTIONS, UNREWARDED, WRONG, checklist
from plan.judge import JUDGE, SORT
from plan.links import QUESTIONS
from plan.manual import MANUAL
from plan.pairs import DATA
from plan.rubric import JUDGE as ITEM
from plan.rubric import WRITE
from plan.write import TASK

OUT = Path(__file__).parents[1] / "contents"
SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}", "|": r"\textbar{}", "‑": "-", "–": "--", "’": "'", "“": "``", "”": "''", "≥": r"$\geq$"}
SOURCES = {"S21": "sookman2021knowledge", "N05": "nice2005obsessive", "G12": "gillihan2012common", "B15": "benito2015therapeutic", "B25": "bernstein2025feasibility", "P10": "simpson2010development", "F10": "foa2010cognitive"}
NAMES = {"fear": "Feared outcome", "visible": "Visible compulsion", "covert": "Compulsion in the head", "avoid": "Avoided situation", "certainty": "Request for certainty", "family": "Relative who helps", "distress": "Rising distress"}


def tex(s: str) -> str:
    s = "".join(SPECIAL.get(c, c) for c in s)
    return re.sub(r'"([^"\n]*)"', r"``\1''", s)


def prompt(title: str, note: str, text: str) -> str:
    text = re.sub(r"\{(\w+)\}", "\x00\\1\x01", text.replace("{{", "{").replace("}}", "}"))
    body = "\n\n".join(tex(x) if x.strip() else "" for x in text.split("\n"))
    body = re.sub("\x00(.*?)\x01", lambda m: rf"\PromptField{{{m[1]}}}", body)
    return f"\\begin{{Prompt}}{{{title}}}{{{note}}}\n{body}\n\\end{{Prompt}}\n"


def links() -> str:
    rows = "\n".join(f"\\textbf{{{NAMES[k]}}}\\newline {{\\itshape {tex(q['matter'])}}} & {tex(q['breaks'])} & {tex(q['feeds'])} & {tex(q['note'])} \\\\\n\\addlinespace" for k, q in QUESTIONS.items())
    head = "The two statements that the judge checks for each kind of link, and what does not count. The line in italics is the example patient of the prompt, who fears asbestos dust and the number 13."
    return f"{head}\n\n\\begin{{table*}}[t]\n\\centering\\footnotesize\n\\begin{{tabularx}}{{\\textwidth}}{{@{{}}L{{.19\\textwidth}}YYY@{{}}}}\n\\toprule\n\\textbf{{Link}} & \\textbf{{Breaks}} & \\textbf{{Feeds}} & \\textbf{{Does not count}} \\\\\n\\midrule\n{rows}\n\\bottomrule\n\\end{{tabularx}}\n\\caption{{Wording of the links as the judge sees it.}}\n\\label{{tab:wording}}\n\\end{{table*}}\n"


def prompts() -> str:
    return "\n".join(
        [
            prompt("Task", "all methods", "{case}\n\n" + TASK),
            prompt("Manual", "Untrained + Manual, reference plans", MANUAL),
            prompt("Which lines belong to which link?", "judge, step 1", SORT),
            prompt("What happens to the link?", "judge, step 2", JUDGE),
            prompt("Writing a rubric", "Rubric reward", WRITE),
            prompt("Judging a criterion", "Rubric reward", ITEM),
            prompt("Ordering eight plans", "blind readers", (Path(__file__).parents[3] / DATA / "eights-instructions.md").read_text().lstrip("# ").replace("{", "{{").replace("}", "}}")),
        ]
    )


def points() -> str:
    alex = next(p for p in patients("dev") if p["id"] == "ocd-course-dev-001")
    cite = lambda s: r"\citealp{" + ",".join(dict.fromkeys(SOURCES[c] for c in re.findall(r"\b([A-Z]\d\d)\b", s))) + "}"
    out, last = [], None
    for x in checklist(alex):
        if x["section"] != last:
            last = x["section"]
            out.append(f"\\addlinespace\\multicolumn{{3}}{{@{{}}l}}{{\\textbf{{{last}. {SECTIONS[last]}}}}} \\\\")
        mark = "$\\circ$" if x["id"] in UNREWARDED else ""
        out.append(f"{mark} & {tex(x['point'])} & {cite(x['source'])} \\\\")
    out.append("\\addlinespace\\multicolumn{3}{@{}l}{\\textbf{Wrong advice, the same for every patient}} \\\\")
    out += [f" & {tex(x['point'])} & {cite(x['source'])} \\\\" for x in WRONG]
    head = "Table~\\ref{tab:points} shows the 20 points as they read for Alex. Points about the patient are filled in from the card by rule. A circle marks the nine points on which the reward is silent."
    return f"{head}\n\n\\begin{{table*}}[t]\n\\centering\\scriptsize\n\\begin{{tabularx}}{{\\textwidth}}{{@{{}}cYL{{.25\\textwidth}}@{{}}}}\n\\toprule\n" + "\n".join(out) + "\n\\bottomrule\n\\end{tabularx}\n\\caption{The checklist for Alex and the four kinds of wrong advice.}\n\\label{tab:points}\n\\end{table*}\n"


for name, text in (("links", links()), ("prompts", prompts()), ("checklist", points())):
    (OUT / f"gen_{name}.tex").write_text(text)
