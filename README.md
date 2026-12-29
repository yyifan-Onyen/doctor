# 治疗真的发生了吗？｜大模型治疗师走完整个暴露疗程

大模型扮演治疗师时，话可以说得很好，治疗却未必发生：患者可能从没真正面对害怕的情境，或者在脑子里做了仪式，治疗师没有问。本项目用强迫症的暴露与反应阻止治疗（ERP）来查这件事。

- **问题**　把整份治疗手册交给大模型，治疗会不会真的发生？没发生时，它缺的是知识，还是控制？
- **环境**　六次会谈、128 个治疗师回合的模拟疗程。患者的行为由固定规则决定并记录：有没有接触、有没有隐蔽仪式、有没有修复。
- **方法**　MGate：不训练模型。模型负责说话，程序负责流程——步骤要有确认过的患者原话才算完成，暴露中何时停留、何时问仪式、何时再次面对由程序决定。
- **状态**　第二版没有测试结果。2026-12-28 起方向扩大为“治疗的单元测试，加上用它做自我改进”：同一个改进流程，只换信号，看治疗师 agent 靠什么才能从失败的治疗里学会把治疗做成（[设计](docs/design/evolve/design.md)）。上面的问题和 MGate 转为其中的案例。尚无临床人员审核。

第一版（三次会谈，标签 `paper-2026-12-28`）已做完，预先定下的支持条件**没有满足**，见[实验日志](docs/exps/2026-12-28_mgate.md)。

[第二版设计](docs/design/ocd-v2/design.md) · [指标](docs/design/ocd-v2/metric.md) · [第一版方案](.agent/GOAL.md) · [当前进度](docs/progress.md) · [环境](docs/environment.md) · [项目约定](.agent/AGENTS.md)

全部对话由模型模拟，不含真实患者数据，也不能作为临床疗效的证据。

```text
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
