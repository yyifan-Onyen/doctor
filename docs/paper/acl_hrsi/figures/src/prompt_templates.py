"""Generate figures/prompt_templates.tex: the prompts of the harness-RSI study, copied verbatim from the code.

Run from acl_hrsi/ with `make prompts` (python3 -I figures/src/prompt_templates.py). The script only reads files of
digital_doctor/ (hbench/, hrsi/); it imports nothing from them, so no model, GPU or API is touched. Python constants and
inline prompts are recovered with `ast`: literal text is copied as is, and every value filled in at run time is shown as
<placeholder>. Text files are copied byte for byte (trailing spaces included). Each box names its source file and the
first 8 hex digits of the file's sha256 at generation time.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve()
PAPER = HERE.parents[2]                 # .../docs/paper/acl_hrsi
ROOT = HERE.parents[5]                  # .../digital_doctor
OUT = PAPER / "figures" / "prompt_templates.tex"

# Run-time values shown as placeholders (keyed by ast.unparse of the expression).
PLACEHOLDERS = {
    "', '.join(self.choices)": "<candidate diagnoses, comma-separated>",
    "self._transcript()": "<consultation so far as Q:/A: lines>",
    "n": "<n_candidates>",
    "situation": "<situation>",
    "convo": "<conversation as role: content lines>",
    "reply": "<draft reply>",
    "problems.strip()": "<problems found>",
    "listing": "<numbered candidate questions>",
    "'\\n'.join((render_rule(r) for r in rules))": "<rules, one rendered rule per line>",
    "len(pairs)": "<number of questions asked>",
    "m_min": "<m_min>",
    "system": "<doctor system message>",
    "notes": "<context decision of W6, if any>",
    "out.strip()": "<output of the planning call>",
    "transcript_text(interactions)": "<transcript as Q:/A: lines>",
    "lettered": "<options as A. ..., B. ...>",
    "task": "<MAQuE task question>",
    "head": "<current harness, last ten edit decisions, round statistics>",
    "contrasts": "<[CONTRASTS] blocks>",
    "n_edits": "<N>",
    "i": "<k>",
    "edit.get('type')": "<edit type>",
    "r['id']": "<rule id>",
    "clean_when(r['when'])": "<condition>",
    "str(r['do']).strip()": "<action>",
    "e['state']": "<state>",
    "e['action']": "<action>",
}
IFEXP = {  # conditional expressions, shown as alternatives
    "'passed' if not fails else 'rejected - ' + '; '.join(fails)": "<passed | rejected - reasons>",
    "notes + '\\n\\n' if notes else ''": "<context decision of W6 and a blank line, if W6 ran>",
}


def sha8(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


class Module:
    def __init__(self, path: Path):
        self.path = path
        self.tree = ast.parse(path.read_text(encoding="utf-8"))
        self.consts = {}
        for node in self.tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self.consts[node.targets[0].id] = node.value

    def render(self, node) -> str:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.JoinedStr):
            return "".join(self.render(v) for v in node.values)
        if isinstance(node, ast.FormattedValue):
            return self.render(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.render(node.left) + self.render(node.right)
        if isinstance(node, ast.IfExp):
            src = ast.unparse(node)
            return IFEXP.get(src, f"<{src}>")
        src = ast.unparse(node)
        if src in PLACEHOLDERS:
            return PLACEHOLDERS[src]
        if isinstance(node, ast.Name) and node.id in self.consts:
            value = self.consts[node.id]
            if isinstance(value, (ast.Constant, ast.JoinedStr, ast.BinOp)):
                return self.render(value)
        return f"<{src}>"

    def const(self, name: str) -> str:
        return self.render(self.consts[name])

    def dict_const(self, name: str):
        return ast.literal_eval(self.consts[name])

    def function(self, qualname: str):
        parts = qualname.split(".")
        scope = self.tree.body
        node = None
        for part in parts:
            node = next(n for n in scope if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part)
            scope = node.body
        return node

    def assigned(self, qualname: str, var: str) -> str:
        fn = self.function(qualname)
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in node.targets):
                return self.render(node.value)
        raise KeyError(f"{qualname}: no assignment to {var}")

    def returned(self, qualname: str) -> str:
        fn = self.function(qualname)
        rets = [n for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None]
        return self.render(rets[-1].value)

    def list_lines(self, qualname: str, var: str) -> str:
        """Initial list literal plus every var.append(...) in order, joined by newlines."""
        fn = self.function(qualname)
        loops = [n for n in ast.walk(fn) if isinstance(n, (ast.For, ast.While))]
        found = []  # (line number, text) in source order
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in node.targets):
                if isinstance(node.value, ast.List):
                    found += [(e.lineno, self.render(e)) for e in node.value.elts]
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append"
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == var):
                text = self.render(node.args[0])
                if any(lp.lineno <= node.lineno <= lp.end_lineno for lp in loops):
                    text += "    [one line per edit]"
                found.append((node.lineno, text))
        return "\n".join(t for _, t in sorted(found, key=lambda x: x[0]))


def tex(s: str) -> str:
    out = []
    for ch in s:
        out.append({"_": r"\_", "&": r"\&", "%": r"\%", "#": r"\#", "$": r"\$", "{": r"\{", "}": r"\}",
                    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}.get(ch, ch))
    return "".join(out)


def box(title: str, source: str, text: str) -> str:
    assert "\\end{Verbatim}" not in text
    return ("\\begin{tcolorbox}[breakable, title={" + tex(title) + " \\hfill{\\normalfont\\scriptsize\\texttt{" + tex(source)
            + "}}}]\n"
            "\\begin{Verbatim}[breaklines=true, breakanywhere=true, formatcom=\\normalfont, fontsize=\\footnotesize]\n"
            + text.rstrip("\n") + "\n\\end{Verbatim}\n\\end{tcolorbox}\n")


def file_box(title: str, path: Path) -> str:
    return f"% {rel(path)} (sha256 {sha8(path)}...), copied byte for byte.\n" + box(title, f"{rel(path)} @ {sha8(path)}",
                                                                                     path.read_text(encoding="utf-8"))


def code_box(title: str, mod: Module, where: str, text: str) -> str:
    src = f"{rel(mod.path)}: {where}"
    return f"% {src} (file sha256 {sha8(mod.path)}...), literal text copied, run-time values as <...>.\n" + box(
        title, f"{rel(mod.path)} @ {sha8(mod.path)}", text)


def main() -> None:
    harness = Module(ROOT / "hrsi" / "harness.py")
    reflect = Module(ROOT / "hrsi" / "reflect.py")
    lstack = Module(ROOT / "hbench" / "lstack.py")
    parts = ["% Generated by figures/src/prompt_templates.py from digital_doctor/hbench and digital_doctor/hrsi; do not edit.\n"
             "% Placeholders in angle brackets are filled at run time by the code.\n"]

    parts.append("\\subsection{Doctor System Prompts}\n\\label{app:prompts_doctor}\n\n"
                 "The initial harness $H_0$ uses the official prompt of each benchmark as $S$; the hand-written prompts "
                 "(row 2) were frozen on 2026-12-02 before any pilot output. In MAQuE prompts, \\texttt{\\{choices\\}} "
                 "and \\texttt{\\{max\\_questions\\}} are filled per case. Doctor-R1's training prompt is one of the two "
                 "candidates of rule D3, adapted to each benchmark's protocol.\n\n")
    parts.append(file_box("MAQuE official doctor prompt ($S_0$ of $H^{MAQ}_0$)", ROOT / "hbench" / "harness" / "maque_official.txt"))
    parts.append(file_box("HealthBench official system message ($S_0$ of $H^{HB}_0$)", ROOT / "hbench" / "harness" / "healthbench_official.txt"))
    parts.append(file_box("Hand-written MAQuE prompt v1 (row 2)", ROOT / "hbench" / "prompts" / "maque_inquiry_v1.txt"))
    parts.append(file_box("Hand-written HealthBench prompt v1 (row 2)", ROOT / "hbench" / "prompts" / "healthbench_reply_v1.txt"))
    parts.append(file_box("Doctor-R1 training prompt (candidate for D3)", ROOT / "hbench" / "harness" / "doctor_r1_policy.txt"))

    parts.append("\n\\subsection{Harness Rendering and Workflow Modules}\n\\label{app:prompts_modules}\n\n"
                 "The doctor's system message is $S$ followed by the sections below, in this order; sections that are "
                 "empty are omitted. Rules and experience entries are rendered as shown.\n\n")
    render = "\n".join([
        "<S with {choices}, {max_questions} filled>",
        "",
        harness.const("RULES_HEADER"),
        harness.returned("render_rule"),
        "...",
        "",
        harness.const("PROC_HEADER"),
        "- " + harness.const("W1_THINKING_TEXT") + "    [W1, mode thinking]",
        "- " + harness.const("W3_TEXT") + "    [W3; default criterion: " + harness.const("W3_DEFAULT_CRITERION") + "]",
        "- " + harness.const("SCRATCH_TEXT") + "    [models without thinking]",
        "",
        harness.const("EXP_HEADER"),
        harness.returned("render_entry"),
    ])
    parts.append(code_box("Rendered doctor system message", harness, "Harness.system_message, render_rule, render_entry", render))
    parts.append(code_box("W4: rule selection (one call per consultation or reply)", harness, "select_rules",
                          harness.assigned("select_rules", "prompt")))
    parts.append(code_box("W1 planner mode: private differential (user message; its output is appended to the system message)",
                          harness, "MaqueDoctor._plan",
                          harness.assigned("MaqueDoctor._plan", "prompt") + "\n\n[appended as]\n" + harness.returned("MaqueDoctor._plan")))
    parts.append(code_box("W2: candidate questions (system message)", harness, "MaqueDoctor._w2",
                          harness.assigned("MaqueDoctor._w2", "gen")))
    parts.append(code_box("W2: selection of the most discriminating question (user message)", harness, "MaqueDoctor._w2",
                          harness.assigned("MaqueDoctor._w2", "pick")))
    parts.append(code_box("W3: re-ask after an early ``end consultation'' (system message)", harness, "MaqueDoctor.ask",
                          harness.assigned("MaqueDoctor.ask", "nudge")))
    parts.append(code_box("W6: context decision (HealthBench, user message)", harness, "hb_reply",
                          harness.assigned("hb_reply", "q")))
    parts.append(code_box("W5: self-check of the draft (HealthBench, user message)", harness, "hb_reply",
                          harness.assigned("hb_reply", "check")))
    parts.append(code_box("W5: rewrite (HealthBench, appended to the system message)", harness, "hb_reply",
                          harness.assigned("hb_reply", "notes2")))
    compiled = harness.dict_const("COMPILED_RULES")
    parts.append(code_box("Single-call version: rules that replace W2, W5 and W6", harness, "COMPILED_RULES",
                          "\n".join(f"[{k}, category {v['category']}] When {v['when']}: {v['do']}" for k, v in compiled.items())))

    parts.append("\n\\subsection{Reflector}\n\\label{app:prompts_reflector}\n\n"
                 "The same frozen Qwen3-8B reflects with these system prompts (\\texttt{\\{N\\}} = 4). The user message "
                 "holds the current harness, the last ten edit decisions, round statistics and the contrasts; if fewer "
                 "than two edits pass the static checks, the reflector receives the rewrite message once.\n\n")
    parts.append(file_box("Reflector system prompt, MAQuE", ROOT / "hrsi" / "prompts" / "reflect_maque.txt"))
    parts.append(file_box("Reflector system prompt, HealthBench", ROOT / "hrsi" / "prompts" / "reflect_healthbench.txt"))
    parts.append(code_box("Reflector user message (skeleton)", reflect, "build_messages",
                          reflect.assigned("build_messages", "user")))
    parts.append(code_box("Reflector rewrite message", reflect, "rewrite_message", reflect.list_lines("rewrite_message", "lines")))

    parts.append("\n\\subsection{Local Reader}\n\\label{app:prompts_reader}\n\n"
                 "The stack-\\stackL{} reader reads the transcript with lettered options and returns one token; we take the "
                 "log-probabilities of the option letters, once in the original and once in the reversed order.\n\n")
    parts.append(code_box("Local MAQuE reader (system and user message)", lstack, "READER_SYSTEM, reader_messages",
                          "[system]\n" + lstack.const("READER_SYSTEM") + "\n[user]\n" + lstack.assigned("reader_messages", "user")))

    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {OUT.relative_to(PAPER)}")


if __name__ == "__main__":
    main()
