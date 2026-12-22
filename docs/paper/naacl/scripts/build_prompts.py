"""Prompt-template figures (figures/prompt_templates.tex) taken verbatim from the doctor code.

The boxes are rendered from the constants and message builders in digital_doctor/drsi, which this script
only reads (bytecode writing is disabled, so nothing is created under drsi/):

    drsi/grounded/benchmark.py  SYSTEM (P_sys), CARD (P_card), start/response/form (the turn messages)
    drsi/grounded/reader.py     READER and prompt(): the few-shot training reader
    drsi/grounded/quoted.py     RULE and the message built by read_evidence(): the evaluation reader
                                (captured with a stub in place of the inference socket)
    drsi/grounded/react.py      REACT and HINT, read with ast because importing react.py needs a configured run

Text in braces stands for case-specific content. Rerun after any prompt change:

    python3 docs/paper/naacl/scripts/build_prompts.py
"""
import ast
from pathlib import Path
import sys

sys.dont_write_bytecode = True
PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parents[2]
sys.path.insert(0, str(REPO))

from drsi.grounded import benchmark, quoted, reader  # noqa: E402


def react_constants():
    """REACT and HINT from react.py without importing it (its imports need DRSI_* run variables)."""
    tree = ast.parse((REPO / "drsi" / "grounded" / "react.py").read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "REACT":
                values[name] = eval(compile(ast.Expression(node.value), "react.py", "eval"), {"SYSTEM": benchmark.SYSTEM})
            elif name == "HINT":
                values[name] = ast.literal_eval(node.value)
    return values["REACT"], values["HINT"]


def evaluation_reader():
    """The evaluation reader's two messages for one attribute, captured from quoted.read_evidence()."""
    captured = []

    def stub(role, request):
        captured.extend(request["rows"])
        return [dict(text='["D", ""]', finish="stop") for _ in request["rows"]]

    quoted.rpc = stub
    quoted.read_evidence(["{reply}"], ["{target object}"])
    system, user = captured[0]["messages"]
    return system["content"], user["content"].replace(reader.AXES[0], "{attribute question}")


def box(title, text):
    if r"\end{Verbatim}" in text:
        raise ValueError("Prompt text would end the Verbatim environment")
    return "\n".join([rf"\begin{{tcolorbox}}[title={title}]",
                      r"\begin{Verbatim}[breaklines=true, breakanywhere=true, formatcom=\normalfont, fontsize=\small]",
                      text, r"\end{Verbatim}", r"\end{tcolorbox}"])


def figure(boxes, caption, label):
    return "\n".join([r"\begin{figure*}[ht]", *[box(t, x) for t, x in boxes], rf"\caption{{{caption}}}",
                      rf"\label{{{label}}}", r"\end{figure*}"])


def main():
    # A placeholder case in which the doctor asks question 1 and then question 2.
    case = dict(opening="{opening}", questions=[f"{{question {i}}}" for i in range(1, 6)],
                answers=[f"{{answer {i}}}" for i in range(1, 6)], menus=[list(range(5)), list(range(5))],
                forms=list(range(9)))
    doctor = figure(
        [(r"System Prompt $P_{\mathrm{sys}}$", benchmark.SYSTEM),
         (r"Interview Prompt $P_{\mathrm{card}}$ (Appended to $P_{\mathrm{sys}}$)", benchmark.CARD.strip()),
         ("First Patient Message", benchmark.start(case)),
         ("Second Patient Message", benchmark.response(case, [0], 0)),
         ("Final Patient Message", benchmark.response(case, [0, 1], 1)),
         ("Structured Interpretation Form (Appended to the Final Patient Message)", benchmark.form(case))],
        r"Doctor prompts. Every evaluated method uses $P_{\mathrm{sys}}$; during collection $P_{\mathrm{card}}$ is "
        r"appended to it for two of the three question paths and for one of the two English drafts. Text in braces "
        r"is case-specific: the five menu entries are the initial-reason and later-behavior questions for each object "
        r"and a question about current feelings, shuffled per pair and turn. The structured form branches from the "
        r"same history as the English reply; its nine options are shuffled per pair and shown here in canonical order.",
        "fig:doctor_prompts")
    react, hint = react_constants()
    react_figure = figure(
        [("ReAct System Prompt", react),
         ("ReAct Action Reminders", "\n".join(hint[k] for k in ("ask", "record", "respond")))],
        r"ReAct prompt. The ReAct system prompt contains $P_{\mathrm{sys}}$ and replaces it. One reminder is appended "
        r"to the patient message at each question turn, at the structured form and at the reply request, respectively.",
        "fig:react_prompt")
    training = figure(
        [("Training Reader: System Prompt", reader.READER),
         ("Training Reader: Initial Reason", reader.prompt("{reply}", "{target object}", 0)[1]["content"]),
         ("Training Reader: Subsequent Behavior", reader.prompt("{reply}", "{target object}", 1)[1]["content"])],
        r"Training reader prompts. The few-shot training reader ranks the two English drafts during collection and "
        r"scores GRPO replies. It reads one attribute at a time and answers with a single constrained letter.",
        "fig:training_reader_prompts")
    system, user = evaluation_reader()
    evaluation = figure(
        [("Evaluation Reader: System Prompt", system),
         ("Evaluation Reader: User Message", user)],
        r"Evaluation reader prompts. The evaluation reader scores development and test replies with reasoning decoding, "
        r"one attribute at a time, and must quote the reply verbatim for every asserted attribute. \{attribute "
        r"question\} is the training reader's question for the requested attribute (Figure~\ref{fig:training_reader_prompts}).",
        "fig:evaluation_reader_prompts")
    header = ("% Generated by scripts/build_prompts.py from drsi/grounded/{benchmark,reader,quoted,react}.py;\n"
              "% edit the script or the doctor code, not this file.\n")
    out = PAPER / "figures" / "prompt_templates.tex"
    out.write_text(header + "\n\n".join([doctor, react_figure, training, evaluation]) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
