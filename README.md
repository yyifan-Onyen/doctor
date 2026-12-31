# Digital Doctor｜Break or Feed? 训练模型写出要改得更少的治疗方案

强迫症靠一个循环维持：害怕，做强迫行为，暂时好受，下次更怕。大模型说得出这个原理，写方案时却常常违背它。例如 Alex 怕细菌让家人得重病，反复洗手；Qwen3-4B 让 Alex 一有冲动就深呼吸、听音乐，等于换一种办法求缓解。

本项目问：**怎样训练模型，让它写的治疗方案，专业人员需要改得更少？** 我们要检验的观点是：奖励去问“这条建议对这位病人的循环做了什么”，训练出的方案需要的必要修改更少。

- **任务**　一位病人，一次 inference，一份不超过 900 词的方案。
- **奖励（Break-or-Feed）**　把病人的循环拆成 9–11 个环节，方案打断一个记 +1，没提记 0，在维持它记 −1，取平均。
- **主实验**　Untrained、Untrained + Manual、SFT、Rubric reward、Break-or-Feed；Qwen3-4B 与 8B，用 verl 训练。
- **两个消融，只做 4B**　助长环节不扣分；所有病人用相同的环节。[实验清单](docs/design/plan/experiments.md)
- **状态**　还没有训练结果，见[当前进度](docs/progress.md)。病人全部由模型编写，标准和标签没有临床人员审核，不能作为疗效的证据。

[研究目标](.agent/GOAL.md) · [当前进度](docs/progress.md) · [实验记录](docs/experiment/README.md) · [环境](docs/environment.md) · [项目约定](AGENTS.md)

```text
plan/                       病人、方案、奖励和评委
  llm.py                    本地模型服务的客户端
  links.py                  从病人卡按规则得到环节，以及奖励
  judge.py                  评委：先把方案逐行归到环节，再判打断还是维持
  check_judge.py effects.py 检查评委；给一批方案打分并比较两个评委
  manual.py write.py        提示里的治疗手册；生成方案
  seeds.py people.py        新病人：程序定内容，gpt-oss-20b 写成人，查重
  references.py rubric.py   SFT 的参考方案；Rubric reward（按 Rubrics as Rewards）
  checklist.py score.py report.py   自动测试的 20 条标准和 4 种错误建议；出表
  eights.py pairs.py signals.py     训练前检验奖励，以及没有采用的奖励
  review.py prefer.py items.py      方案要改多少；奖励偏向什么；通用条目查错
train/                      verl 训练：数据、奖励、计时
data/plan/ data/personas/   合成病人、评委的检查材料
configs/ scripts/           本地 vLLM 服务与训练入口
tests/                      python -m tests
docs/paper/                 论文源码
```

```bash
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python
$PY -m tests
$PY -m plan.write qwen4b untrained                 # 开发病人的方案
$PY -m plan.effects oss20b FILE...                 # 每个环节被打断还是被维持
$PY -m plan.effects agree FILE...                  # 两个评委的一致性
$PY -m plan.people train                           # 造病人
$PY -m plan.references train 4 && $PY -m plan.rubric train
```

运行产物在 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/plan/`，不进 Git。

## 以前的研究

都停在各自的结论上。代码 2026-12-31 从主分支删掉，要重现旧结果，取标签 [`archive/pre-cleanup-2026-12-31`](https://github.com/yyifan-Onyen/doctor/tree/archive/pre-cleanup-2026-12-31)；更早的研究见[实验记录索引](docs/experiment/README.md)。

| 研究 | 标签里的代码 | 结论 |
| --- | --- | --- |
| AI 督导能否看出新手治疗师的错 | `supervise/` | 第一次检查没有通过，[记录](docs/experiment/2026-12-29_supervise.md) |
| 自我改进的 harness | `evolve/` | 16 个修改，0 个通过，[记录](docs/experiment/2026-12-29_evolve.md) |
| 六次会谈的暴露治疗 | `course/` | 第一次检查没有通过，[记录](docs/experiment/2026-12-28_course.md) |
| 第一版 MGate，三次会谈 | `mgate/` | 预先定下的支持条件**没有满足**，[实验日志](docs/exps/2026-12-28_mgate.md)，论文在标签 `paper-2026-12-28` |
