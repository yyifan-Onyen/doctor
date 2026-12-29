# Digital Doctor｜用 AI 教新手治疗师做强迫症的暴露治疗

AI 已经懂怎么治强迫症，缺的是会治的人。本项目问：**AI 督导能不能看出新手治疗师的一次暴露治疗错在哪里，尤其是对话里看着顺利、其实没做成的那些，并教会他改？**

- **模拟的患者**　行为由固定规则决定并记录：有没有真的面对害怕的情境，有没有在心里做强迫行为，治疗师问出来没有。对话里看不见的事，记录里有。
- **AI 督导**　只读逐字稿，指出错在哪一步、哪一回合、该怎么说。用患者的记录检查它说得对不对。
- **状态**　2026-12-29 起的新方向，还没有结果。没有临床人员审核过，也没有真人参加过。

之前的研究都停在各自的结论上：[暴露治疗的疗程和 MGate](docs/design/ocd-v2/design.md)、[自我改进的小试验](docs/design/evolve/design.md)（16 个修改，0 个通过）、第一版（三次会谈，标签 `paper-2026-12-28`，预先定下的支持条件**没有满足**，见[实验日志](docs/exps/2026-12-28_mgate.md)）。

[研究目标](.agent/GOAL.md) · [督导实验的指标](docs/design/supervise/metric.md) · [当前进度](docs/progress.md) · [环境](docs/environment.md) · [项目约定](.agent/AGENTS.md)

全部对话由模型模拟，不含真实患者数据，也不能作为临床疗效的证据。

```text
supervise/                  AI 督导：从记录算标签、只看对话的督导、规则基线、打分
course/                     第二版：六次会谈的整个 ERP 疗程
  milestones.json           27 个里程碑、会谈安排、突发情况与禁止事项，唯一来源
  flow.py                   暴露流程（所有系统读同一份文字，只有 MGate 由程序控制下一步）
  therapist.py              对照组、MGate 与消融
  sim.py patient.py         患者的隐藏状态与规则；判读治疗师的话并给出回复
  measure.py                指标：治疗有没有真正发生
  probe.py                  知道与做到：同一时刻问模型该走哪一步
  personas.py               生成患者卡
  play.py judge.py report.py check.py  跑疗程、盲评、统计、判读模型的检查
evolve/                     自我改进：从自己失败的会谈里改 harness
  harness.py edits.py       能改的部分（触发规则、手册补充、读多少对话）；手写的好修改和坏修改
  episode.py gate.py        短测试：从已有疗程接着跑一次暴露会谈；配对验收
  propose.py search.py rate.py  提案、搜索、对话评分
mgate/                      第一版：三次会谈，随标签 paper-2026-12-28 冻结，不改；第二版复用其中的调用和引文核对
tests/                      python -m tests
data/personas/              冻结的合成病例卡
configs/stack.tsv scripts/serve.sh  本地 vLLM 服务
docs/paper/                 论文源码
```

## 运行第二版

```bash
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python
$PY -m tests
$PY -m course.personas                                   # 生成并冻结患者卡
$PY -m course.play --run dev --systems mgate,cot,protocol --pool qwen8b --split dev
$PY -m course.judge /raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/course/dev/*.jsonl
$PY -m course.report dev --split dev
```

## 运行自我改进的小试验

```bash
R=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs
$PY -m course.play --run starts-tune --systems protocol,cot --pool qwen4b --split tune --skip 8 --until 2 --live   # 前两次会谈，作起点
$PY -m evolve.episode --run A4 --arms h0,loop,placebo --start $R/course/starts-tune/live --patients 008-023
$PY -m evolve.gate $R/evolve/A4/qwen4b-h0-s0.jsonl $R/evolve/A4/qwen4b-loop-s0.jsonl
```

## 运行第一版

```bash
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python
bash scripts/serve.sh up oss-a; bash scripts/serve.sh up qwen8b
$PY -m mgate.play --run dev1 --systems mgate,protocol --disorder ocd --split dev     # 可续跑
$PY -m mgate.judge /raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/mgate/dev1/*.jsonl
$PY -m mgate.report dev1
```

测试集按冻结的计划分批运行，脚本会先核对 `docs/exps/FROZEN.sha256`：

```bash
PART=play  bash scripts/test.sh main0      # 另有 panic、ablation
PART=judge bash scripts/test.sh main0
# 论文的表和图由标签 paper-2026-12-28 里的 docs/paper/scripts/make_results.py 生成
```

运行产物在 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/{course,mgate}/`，不进 Git。早期研究的代码见标签 `archive/revisit-2026-12-28`。
