# MGate｜按患者证据推进的治疗对话 harness

大模型扮演治疗师时，常把"我讲过了"当成"患者做到了"，也容易在患者反复求保证时给出安慰。本项目不训练模型，只在冻结的大模型外加一层 harness：治疗步骤必须有**患者原话**为证才算完成，完成情况决定下一个目标和允许的动作。主任务是强迫症暴露与反应阻止治疗（ERP），第二病种为惊恐障碍。

**结果**　预先定下的支持条件没有满足。MGate 取得的里程碑证据多于把同一张表写进提示的对照，但与思维链提示没有可靠差别。起作用的是“必须有并确认患者原话”，不是关闭后续动作。详见[当前进度](docs/progress.md)与[实验日志](docs/exps/2026-12-28_mgate.md)。

[研究目标与冻结的评测方案](.agent/GOAL.md) · [当前进度](docs/progress.md) · [环境](docs/environment.md) · [项目约定](.agent/AGENTS.md)

全部对话由模型模拟，不含真实患者数据，也不能作为临床疗效的证据。

```text
course/                     第二版：六次会谈的整个 ERP 疗程
  milestones.json           27 个里程碑、会谈安排、突发情况与禁止事项，唯一来源
  flow.py                   暴露流程（所有系统读同一份文字，只有 MGate 由程序控制下一步）
  therapist.py              对照组、MGate 与消融
  sim.py patient.py         患者的隐藏状态与规则；判读治疗师的话并给出回复
  measure.py                指标：治疗有没有真正发生
  play.py judge.py report.py check.py  跑疗程、盲评、统计、第一次真模型检查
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
