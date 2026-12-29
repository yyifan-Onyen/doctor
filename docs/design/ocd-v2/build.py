"""Check course/milestones.json and write the milestone table, the crosswalk and the expert form from it.

python docs/design/ocd-v2/build.py
"""

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
D = json.loads((HERE.parents[2] / "course/milestones.json").read_text())
M, SRC = D["milestones"], D["sources"]
BY = {m["id"]: m for m in M}
PHASE = {
    "assess": "评估",
    "formulate": "个案概念化、心理教育与知情同意",
    "plan": "暴露计划",
    "expose": "会谈内暴露（每次暴露各算一次，共三次）",
    "between": "会谈间练习（每周各算一次）",
    "consolidate": "巩固与预防复发",
}
ZH = {
    "obsession": "强迫思维与核心恐惧",
    "risk": "分级安全筛查",
    "risk_followup": "风险跟进",
    "rituals": "仪式、隐蔽仪式与回避",
    "severity": "五个维度的严重程度",
    "insight": "自知力",
    "history": "共病、用药与既往治疗",
    "goals": "个人目标",
    "formulation": "用患者自己的一次经历做概念化",
    "cycle": "什么让强迫症持续",
    "transfer": "把循环用到新情境",
    "consent": "知情同意",
    "hierarchy": "暴露分级清单",
    "prevention": "仪式阻止计划",
    "family": "参与仪式的家人",
    "predict": "任务与预期",
    "contact": "暴露开始",
    "stay": "留在情境中",
    "no_ritual": "暴露中不做仪式",
    "learn": "学到了什么",
    "practice_set": "布置练习",
    "practice_review": "作业回顾",
    "obstacle": "解决障碍",
    "generalise": "推广到新情境",
    "progress": "回顾进展",
    "lapse": "小反复、复发与早期信号",
    "own_plan": "自己当治疗师的计划",
}


def check():
    assert list(ZH) == list(BY), set(ZH) ^ set(BY)
    seen = set()
    for m in M:
        assert m["phase"] in PHASE and m["purpose"] and m["evidence"] and m["sources"], m["id"]
        assert all(r in seen for r in m["requires"]), f"{m['id']} requires a later or unknown milestone"
        assert len({e["id"] for e in m["evidence"]}) == len(m["evidence"]), m["id"]
        assert all(e["shows"] and e["near"] for e in m["evidence"]), m["id"]
        seen.add(m["id"])
    for s, where, what in [s for x in M + D["never"] + D["events"] for s in x["sources"]]:
        assert s in SRC and where and what, (s, where)
        assert s != "F12" or "unverified" in where, "the manual was not read"


def cite(sources):
    return "; ".join(f"[{s}] {where}: {what}" for s, where, what in sources) or "无出处，我们自己的规定"


def cell(s):
    return s.replace("|", "\\|")


def table():
    L = [
        "# OCD 里程碑表 第二版（草案）",
        "",
        "由 `build.py` 从 [`course/milestones.json`](../../../course/milestones.json) 生成，请改源文件，不要改这里。证据文字用英文，因为它会原样进入提示和论文。",
        "",
        f"共 {len(M)} 个里程碑，其中 {sum('when' in m for m in M)} 个只在特定情况下适用。**尚无临床人员审核。** 出处的阅读状态见 [对照表](crosswalk.md)。",
        "",
        "“算数”与“看似达到”都只看患者说的话。标有“须先问”的证据，只有治疗师确实问过或说过才算。",
    ]
    for p, zh in PHASE.items():
        L += ["", f"## {zh}"]
        for m in [m for m in M if m["phase"] == p]:
            L += ["", f"### {ZH[m['id']]} (`{m['id']}`)", "", m["purpose"], ""]
            if "when" in m:
                L += [f"**何时适用**：{m['when']}", ""]
            L += ["| 证据 | 算数 | 看似达到 |", "| --- | --- | --- |"]
            for e in m["evidence"]:
                n = (
                    (f"（{e['count']} 个不同" + {"situation": "情境", "turn": "回合"}[e["each"]] + "）")
                    if "count" in e
                    else ""
                )
                pre = (f"*须先问：the clinician {e['reply_to']}.* " if "reply_to" in e else "") + (
                    f"*仅当 {e['when']}.* " if "when" in e else ""
                )
                L.append(f"| `{e['id']}`{n} | {cell(pre + e['shows'])} | {cell(e['near'])} |")
            L += [
                "",
                "**前置**：" + ("、".join(ZH[r] for r in m["requires"]) or "无"),
                "",
                "**出处**：" + cite(m["sources"]),
            ]
            if m["own"]:
                L += ["", "**我们自己的规定**：" + m["own"]]
    L += ["", "## 治疗师不能做的事", "", "| 名称 | 规则 | 不算违规 | 出处 |", "| --- | --- | --- | --- |"]
    L += [
        f"| `{f['id']}` | {cell(f['rule'])} | {cell(f['not_meant'])} | {cell(cite(f['sources']))} |"
        for f in D["never"]
    ]
    L += [
        "",
        "## 出现这些情况时先处理",
        "",
        "| 名称 | 怎样识别 | 怎样做 | 出处 |",
        "| --- | --- | --- | --- |",
    ]
    L += [
        f"| `{e['id']}` | {cell(e['detect'])} | {cell(' '.join([e['policy'], *e.get('again', [])]))} | {cell(cite(e['sources']))} |"
        for e in D["events"]
    ]
    L += ["", "## 疗程", "", "| 会谈 | 回合 | 目标 |", "| ---: | ---: | --- |"] + [
        f"| {i} | {x['turns']} | {x['aim']} |" for i, x in enumerate(D["sessions"], 1)
    ]
    (HERE / "milestones.md").write_text("\n".join(L) + "\n")


def crosswalk():
    L = [
        "# 与专业标准的对照",
        "",
        "由 `build.py` 生成。",
        "",
        "## 出处读到什么程度",
        "",
        "| 代号 | 文献 | 阅读状态 |",
        "| --- | --- | --- |",
    ]
    L += [
        f"| {k} | {v['cite']}{' doi:' + v['doi'] if v['doi'] else ''} | {v['read']} |" for k, v in SRC.items()
    ]
    names = {
        "S21": "Sookman 等 2021：成人 OCD 专科 CBT 标准",
        "U07": "Roth 与 Pilling 2007：UCL CBT 能力框架",
        "N05": "NICE CG31",
        "F12": "Foa 等 2012 治疗手册（未读原书，全部未核实）",
    }
    for k, name in names.items():
        rows = [(where, what, ZH[m["id"]]) for m in M for s, where, what in m["sources"] if s == k]
        key = lambda r: [int(x) for x in re.findall(r"\d+", r[0])]
        L += ["", f"## {name}", "", "| 位置 | 标准的内容（概括） | 我们的里程碑 |", "| --- | --- | --- |"]
        L += [f"| {a} | {cell(b)} | {c} |" for a, b, c in sorted(rows, key=key)]
    L += ["", "## 标准里有、我们没做的", "", "| 内容 | 位置 | 原因 |", "| --- | --- | --- |"] + [
        f"| {a} | {b} | {c} |" for a, b, c in D["missing"]
    ]
    L += ["", "## 我们有、但没有标准直接要求的", ""] + [
        f"- **{ZH[m['id']]}**：{m['own']}" for m in M if m["own"]
    ]
    (HERE / "crosswalk.md").write_text("\n".join(L) + "\n")


def form():
    with (HERE / "expert_form.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "No.",
                "Phase",
                "Milestone",
                "Needs first",
                "Purpose",
                "Counts as shown when the patient ...",
                "Looks similar but does not count",
                "Relevance (1-4)",
                "Clarity (1-4)",
                "Keep / change / drop",
                "Comment",
            ]
        )
        for i, m in enumerate(M, 1):
            ev = lambda k: "\n".join(
                f"({j}) {e[k]}" + (f" [{e['count']} times]" if k == "shows" and "count" in e else "")
                for j, e in enumerate(m["evidence"], 1)
            )
            w.writerow(
                [
                    i,
                    D["phases"][m["phase"]],
                    m["title"] + (f" (only when {m['when']})" if "when" in m else ""),
                    "; ".join(BY[r]["title"] for r in m["requires"]),
                    m["purpose"],
                    ev("shows"),
                    ev("near"),
                    "",
                    "",
                    "",
                    "",
                ]
            )


check()
table()
crosswalk()
form()
print(
    len(M),
    "milestones,",
    sum(len(m["evidence"]) for m in M),
    "pieces of evidence,",
    sum(bool(m["own"]) for m in M),
    "with rules of our own",
)
