# MGate｜按患者证据推进的治疗对话 harness

大模型扮演治疗师时，常把"我讲过了"当成"患者做到了"，也容易在患者反复求保证时给出安慰。本项目不训练模型，只在冻结的大模型外加一层 harness：治疗步骤必须有**患者原话**为证才算完成，完成情况决定下一个目标和允许的动作。主任务是强迫症暴露与反应阻止治疗（ERP），第二病种为惊恐障碍。

**结果**　预先定下的支持条件没有满足。MGate 取得的里程碑证据多于把同一张表写进提示的对照，但与思维链提示没有可靠差别。起作用的是“必须有并确认患者原话”，不是关闭后续动作。详见[当前进度](docs/progress.md)与[实验日志](docs/exps/2026-12-28_mgate.md)。

[研究目标与冻结的评测方案](.agent/GOAL.md) · [当前进度](docs/progress.md) · [环境](docs/environment.md) · [项目约定](.agent/AGENTS.md)

全部对话由模型模拟，不含真实患者数据，也不能作为临床疗效的证据。

```text
mgate/
  tables/{ocd,panic}.json   里程碑、证据项、动作前置、禁止事项、事件处理规则
  table.py                  里程碑状态与动作门控，引文逐字核对
  therapist.py              对照组、MGate 与消融
  patient.py personas.py    模拟患者与病例卡
  play.py judge.py report.py  跑对话、盲评、统计
data/personas/              冻结的合成病例卡（dev / test）
configs/stack.tsv scripts/serve.sh  本地 vLLM 服务
docs/paper/                 论文源码
```

## 运行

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
PYTHONPATH=. $PY docs/paper/scripts/make_results.py   # 参数见 docs/paper/README.md
```

运行产物在 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/runs/mgate/`，不进 Git。早期研究的代码见标签 `archive/revisit-2026-12-28`。
