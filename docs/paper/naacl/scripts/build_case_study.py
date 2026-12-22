"""Case-study figure (figures/case_studies.tex): one paired test case answered by one evaluated model.

Reads the frozen evaluation record runs/<run>/<split>/<name>.json and the cases data/<run>/<split>.json on the
doctor RAID (read-only) and draws both twins of one pair in coloured dialogue boxes: the shared opening with
the first menu, the doctor's two menu questions, the patients' answers and request, the structured decision
(with its exact score S) and the English reply (with its exploratory reader score). Patient messages are on
the left, doctor outputs on the right. The option labels come from drsi/grounded/benchmark.py (read-only).

    python3 docs/paper/naacl/scripts/build_case_study.py grounded-qwen3-4b s6221-on-r8 test-01-w0-p05
    python3 docs/paper/naacl/scripts/build_case_study.py grounded-r4-4b s6221-on-r4 <pair id>      # r4 runs

List pairs with --list (optionally --where identical-decision) to pick another one.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER.parents[2]))
from drsi.grounded.benchmark import AFTER, LETTERS, PURPOSE, STATES  # noqa: E402

RAID = Path("/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor")
SIZES = {"1p7b": "Qwen3-1.7B", "4b": "Qwen3-4B"}

STYLE = r"""\definecolor{drcasepatient}{RGB}{190,95,0}
\definecolor{drcasedoctor}{RGB}{20,42,177}
\definecolor{drcasetag}{RGB}{100,48,155}
\definecolor{drcasepaper}{RGB}{249,250,252}
\newsavebox{\drcasebody}
\newcommand{\drcaseheader}[2]{\colorbox{#1}{\parbox{\dimexpr\linewidth-2\fboxsep\relax}{\color{white}\bfseries\scriptsize #2}}}
\newenvironment{drpatientbox}[1]{%
  \def\drcasetitle{#1}\begin{lrbox}{\drcasebody}%
  \begin{minipage}{\dimexpr.92\linewidth-2\fboxsep-2\fboxrule\relax}\scriptsize\raggedright
}{%
  \end{minipage}\end{lrbox}\par\noindent
  \begin{minipage}{.92\linewidth}\drcaseheader{drcasepatient}{\drcasetitle}\par\nointerlineskip\noindent
  \fcolorbox{drcasepatient}{drcasepaper}{\usebox{\drcasebody}}\end{minipage}\par\vspace{2.5pt}
}
\newenvironment{drdoctorbox}[1]{%
  \def\drcasetitle{#1}\begin{lrbox}{\drcasebody}%
  \begin{minipage}{\dimexpr.92\linewidth-2\fboxsep-2\fboxrule\relax}\scriptsize\raggedright
}{%
  \end{minipage}\end{lrbox}\par\noindent\hfill
  \begin{minipage}{.92\linewidth}\drcaseheader{drcasedoctor}{\drcasetitle}\par\nointerlineskip\noindent
  \fcolorbox{drcasedoctor}{drcasepaper}{\usebox{\drcasebody}}\end{minipage}\par\vspace{2.5pt}
}
\newcommand{\drcaseletter}[1]{\textcolor{drcasetag}{\textless choice\textgreater}#1\textcolor{drcasetag}{\textless/choice\textgreater}}
\newcommand{\drcaseomit}[1]{{\itshape[#1]}}
\newcommand{\drcasetwin}[1]{\par\noindent{\scriptsize\bfseries #1}\par\vspace{2pt}}"""


def tex(text):
    out = []
    for ch in text:
        out.append({"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                    "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    '"': r"\textquotedbl{}", "<": r"\textless{}", ">": r"\textgreater{}"}.get(ch, ch))
    return "".join(out).replace("\n", r"\par" + "\n")


def describe(run, name):
    """A readable model label from the run and record names."""
    size = next((v for k, v in SIZES.items() if run.endswith("-" + k) or f"-{k}-" in run), run)
    m = re.fullmatch(r"s(\d+)-(on|static|decision)-r(\d+)(-card)?", name)
    if m:
        method = {"on": "DoctorRSI", "static": "the fixed collector", "decision": "decision supervision"}[m.group(2)]
        return f"{method} ({size}, seed {m.group(1)}, round {m.group(3)}{', interview prompt' if m.group(4) else ''})"
    m = re.fullmatch(r"s(\d+)-(once|grpo)", name)
    if m:
        return f"{'one-shot SFT' if m.group(2) == 'once' else 'GRPO'} ({size}, seed {m.group(1)})"
    base = {"raw": "Vanilla", "prompt": "Vanilla with the interview prompt", "react": "ReAct", "oracle": "oracle questions",
            "20b": "the gpt-oss-20b doctor"}
    return f"{base.get(name, name)} ({size})"


SHORT = (("practical task", "seeking certainty", "unresolved"), ("moved on", "returned", "unresolved"))  # Section 3.2


def state(pair):
    return f"{PURPOSE[pair[0]]}; {AFTER[pair[1]]}"


def short(pair):
    return f"({SHORT[0][pair[0]]}, {SHORT[1][pair[1]]})"


def answer(content):
    """The patient's reply to the chosen question, without the menu that follows it."""
    return content.split("\nChoose your last question.")[0]


def build(run, name, pair_id, split):
    rows = json.loads((RAID / "runs" / run / split / f"{name}.json").read_text())
    cases = {c["id"]: c for c in json.loads((RAID / "data" / run / f"{split}.json").read_text())}
    twins = sorted((r for r in rows if r["pair"] == pair_id), key=lambda r: r["id"])
    if len(twins) != 2:
        raise SystemExit(f"{pair_id}: expected two records in {run}/{split}/{name}.json, found {len(twins)}")
    keys = [cases[r["id"]] for r in twins]
    if twins[0]["history"][0] != twins[1]["history"][0]:
        raise SystemExit("The twins' openings differ")
    shared_first = twins[0]["history"][1] == twins[1]["history"][1]
    attribute = "initial reason" if keys[0]["truth"][0] != keys[1]["truth"][0] else "later behavior"
    lines = [f"% Source: {RAID}/runs/{run}/{split}/{name}.json",
             f"%         cases from {RAID}/data/{run}/{split}.json",
             f"% Pair: {pair_id} (twin A {twins[0]['id']}, twin B {twins[1]['id']}); model: {describe(run, name)}.",
             f"% Generated by: python3 scripts/build_case_study.py {run} {name} {pair_id}"
             + ("" if split == "test" else f" --split {split}"),
             "% Edit the script, not this file.", "", STYLE, "", r"\begin{figure*}[!ht]", r"\setlength{\fboxsep}{2.6pt}%",
             r"\begin{drpatientbox}{Patient (Opening, Both Twins)}", tex(twins[0]["history"][0]["content"]),
             r"\end{drpatientbox}"]
    if shared_first:
        lines += [r"\begin{drdoctorbox}{Doctor (First Question, Both Twins)}",
                  rf"\drcaseletter{{{tex(twins[0]['history'][1]['content'])}}}", r"\end{drdoctorbox}"]
    columns = []
    for tag, r, c in zip("AB", twins, keys):
        h = r["history"]
        letter = LETTERS[c["forms"].index(STATES.index(tuple(r["decision"])))]
        col = [r"\begin{minipage}[t]{.485\textwidth}", rf"\drcasetwin{{Twin {tag}: hidden key $y^\star=$ {tex(short(c['truth']))}}}"]
        if not shared_first:
            col += [r"\begin{drdoctorbox}{Doctor (First Question)}", rf"\drcaseletter{{{tex(h[1]['content'])}}}",
                    r"\end{drdoctorbox}"]
        col += [r"\begin{drpatientbox}{Patient (First Answer)}", tex(answer(h[2]["content"])) + r"\par",
                r"Choose your last question. \drcaseomit{Menu A--E omitted.}", r"\end{drpatientbox}",
                r"\begin{drdoctorbox}{Doctor (Second Question)}", rf"\drcaseletter{{{tex(h[3]['content'])}}}",
                r"\end{drdoctorbox}",
                r"\begin{drpatientbox}{Patient (Second Answer and Request)}", tex(h[4]["content"]), r"\end{drpatientbox}",
                rf"\begin{{drdoctorbox}}{{Doctor (Structured Decision, $S={r['decision_score']}$)}}",
                rf"\drcaseomit{{Form with nine options omitted.}}\par \drcaseletter{{{letter}}} {tex(state(r['decision']))}",
                r"\end{drdoctorbox}",
                rf"\begin{{drdoctorbox}}{{Doctor (English Reply, Reader Score {r['prose_score']})}}",
                tex(r["reply"]) if r["valid"] else r"\drcaseomit{No valid reply.}", r"\end{drdoctorbox}",
                r"\end{minipage}"]
        columns.append("\n".join(col))
    lines += [r"\par\vspace{2pt}\noindent", columns[0] + r"\hfill", columns[1]]
    asked = all(sorted(r["questions"]) == sorted([2 * c["target"], 2 * c["target"] + 1]) for r, c in zip(twins, keys))
    notes = [f"Paired test case answered by {describe(run, name)}. The two twins share the opening and both menus; "
             f"only the patient's disclosure of the {attribute} differs."]
    if twins[0]["questions"] == twins[1]["questions"]:
        notes.append("The doctor asks the same two questions of both twins" + (", the two target questions." if asked else "."))
    if twins[0]["decision"] == twins[1]["decision"]:
        notes.append("It records the same structured interpretation for both twins.")
    notes.append("Patient messages are aligned on the left and doctor outputs on the right; the structured decision and "
                 "the English reply branch from the same history and cannot see each other.")
    lines += [rf"\caption{{{' '.join(notes)}}}", r"\label{fig:paired_case_study}", r"\end{figure*}"]
    return "\n".join(lines) + "\n"


def list_pairs(run, name, split, where):
    rows = json.loads((RAID / "runs" / run / split / f"{name}.json").read_text())
    by = defaultdict(list)
    for r in rows:
        by[r["pair"]].append(r)
    for pair, (a, b) in sorted((p, sorted(v, key=lambda r: r["id"])) for p, v in by.items()):
        same = a["decision"] == b["decision"]
        if where == "identical-decision" and not same:
            continue
        print(pair, "S", a["decision_score"], b["decision_score"], "questions", a["questions"], b["questions"],
              "same decision" if same else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", help="run directory under runs/, e.g. grounded-qwen3-4b or grounded-r4-4b")
    parser.add_argument("name", help="evaluation record, e.g. s6221-on-r8 (qwen3) or s6221-on-r4 (r4)")
    parser.add_argument("pair", nargs="?", help="pair id, e.g. test-01-w0-p05")
    parser.add_argument("--split", default="test", choices=("dev", "test", "stress"))
    parser.add_argument("--list", action="store_true", help="list the pairs of the record instead")
    parser.add_argument("--where", choices=("identical-decision",), help="filter for --list")
    args = parser.parse_args()
    if args.list or not args.pair:
        list_pairs(args.run, args.name, args.split, args.where)
        return
    out = PAPER / "figures" / "case_studies.tex"
    out.write_text(build(args.run, args.name, args.pair, args.split))
    print("wrote", out)


if __name__ == "__main__":
    main()
